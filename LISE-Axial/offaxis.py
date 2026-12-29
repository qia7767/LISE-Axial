"""Small CPU TDHFB reference with coupled signed angular modes and finite impact parameter."""
import json,sys,time
from pathlib import Path
import numpy as np
from axial import backend,Axial,E2,HBARC,ETA,W0,bulk
from matched import CYCLIC,Lab,contract,weighted
from azimuth import kernels
from stages import incoming,half_box_map
from run import peak_rss_mib

def herm(a):
    return (a+a.conj().T)*.5

def pauli(s):
    x,y,z=s
    return blocks(z,x-1j*y,x+1j*y,-z)

def blocks(a,b,c,d):
    xp=backend(a)
    return xp.vstack((xp.hstack((a,b)),xp.hstack((c,d))))

class AngularTD(Lab):
    def __init__(self,g,samples,phi_factor=1,cutoff=None):
        super().__init__(g,even_angles=True,phi_factor=phi_factor,cutoff=cutoff)
        n=self.n
        self.phi=np.arange(self.count)*2*np.pi/self.count
        self.x=(np.cos(self.phi[:,None])*g.r).ravel()
        self.y=(np.sin(self.phi[:,None])*g.r).ravel()
        self.z=np.tile(g.z,self.count)
        self.kernel=kernels(g,self.count,samples)
        # i sigma_y K also reverses the orbital Fourier index.
        rev=np.empty(n,int)
        for m in np.unique(self.l):
            rev[self.l==m]=np.flatnonzero(self.l==-m)
        self.rev=np.r_[rev+n,rev]
        self.sign=np.repeat([1.,-1.],n)
        self.adj=self.f.conj().T.copy()
        self.dg=[a.conj().T.copy() for a in self.grad]
        self.px=herm(-1j*self.adj@weighted(self.grad[0],self.w))
        ly=herm(-1j*self.adj@weighted(weighted(self.grad[0],self.z)-weighted(self.grad[2],self.x),self.w))
        self.jy=np.kron(np.eye(2),ly)+np.kron([[0,-.5j],[.5j,0]],np.eye(n))

    def reverse(self,h):
        return h[self.rev[:,None],self.rev[None,:]].conj()*self.sign[:,None]*self.sign

    def translate(self,states,b):
        n=self.n
        if b==0:return states.copy()
        nz=self.grid.nz
        u,_=half_box_map(nz//2)
        side=(u*np.repeat([1.,-1.],nz//2))@u.T
        # p_x acts within each z mode. Displace the two orthogonal half boxes oppositely.
        first=np.flatnonzero([k==1 for _,_,k in self.modes])
        group=np.cumsum([k==1 for _,_,k in self.modes])-1
        z=np.array([k-1 for _,_,k in self.modes])
        ids=first[group]
        p=self.px[ids[:,None],ids]*side[z[:,None],z]
        e,v=np.linalg.eigh(p)
        a=(v*np.exp(-.5j*b*e))@v.conj().T
        unitary=np.kron(np.eye(4),a)
        return unitary@states@unitary.conj().T

    def displace(self,states,b):
        # A projected translation in a box does not exactly move the centroid by b.
        from scipy.optimize import brentq
        def error(scale):
            trial=self.translate(states,scale)
            return self.record(trial,0.)[0][8]-b
        if b==0:return states.copy(),0.
        sign=np.sign(b)
        last=0.
        for scale in sign*np.linspace(abs(b),2*self.grid.radius,16):
            if sign*error(scale)>=0:
                root=brentq(error,*sorted([last,scale]),xtol=1.e-10)
                return self.translate(states,root),root
            last=scale
        raise ValueError('requested transverse distance is unreachable in this basis')

    def local(self,x):
        xp=backend(x)
        def contract(a,b):return xp.einsum('ij,ij->i',a.conj(),b)
        n,f,d=self.n,self.f,self.grad
        uu,ud,du,dd=x[:n,:n],x[:n,n:2*n],x[n:2*n,:n],x[n:2*n,n:2*n]
        rho=uu+dd
        a=f@rho
        density=contract(f,a).real
        gr=xp.array([2*contract(g,a).real for g in d])
        nu=-.5*contract(f,f@(x[:n,2*n:3*n]+x[n:2*n,3*n:]))
        j,spin,curl=xp.zeros((3,3,len(f)))
        spin_matrix=(ud+du,1j*(ud-du),uu-dd)
        for i,jj,k in CYCLIC:
            a=f@spin_matrix[k]
            spin[k]=contract(f,a).real
            j[i]-=contract(d[jj],a).imag
            j[jj]+=contract(d[i],a).imag
            curl[k]=2*contract(d[i],d[jj]@rho).imag
        return density,gr,nu,j,spin,curl,xp.vdot(self.t,rho).real

    def fields(self,states,split=False):
        xp=backend(states) if not isinstance(states,list) else np
        rho,gr,nu,j,s,curl,kin=[xp.stack(x) for x in zip(*(self.local(y) for y in states))]
        g,w=self.grid,self.w
        n,p=rho
        if hasattr(self,"hartree"):
            vc=self.hartree(p)
        else:
            coeff=xp.fft.rfft(p.reshape(self.count,-1),axis=0)*g.w
            vc=xp.fft.irfft(xp.einsum('kij,kj->ki',self.kernel,coeff),n=self.count,axis=0).ravel()
        vx=-E2*xp.cbrt(3*p/xp.pi)
        vol,un,up=bulk(n,p)
        so=W0*gr.sum(axis=0)
        spin=-W0*curl.sum(axis=0)
        vort=-W0*s.sum(axis=0)
        grad=2*ETA*gr+W0*j.sum(axis=0)
        energy=kin.sum()+w@(vol+ETA*(gr**2).sum(axis=(0,1))+p*(.5*vc+.75*vx)
                +(so*j.sum(axis=0)+spin*s.sum(axis=0)).sum(axis=0)-g.g*(abs(nu)**2).sum(axis=0))
        if split:
            return dict(bulk={0:xp.stack([un,up])},direct={0:xp.stack([0*n,vc])},
                        exchange={0:xp.stack([0*n,vx])},surface={1:2*ETA*gr},
                        even_so={1:grad-2*ETA*gr,2:so},odd_so={3:spin,4:vort},
                        pair={5:g.g*nu})
        return energy,rho,([un,up+vc+vx],grad,so,spin,vort,g.g*nu)

    def matrices(self,fields,mu):
        xp=backend(self.f)
        scalar,grad,so,spin,vort,delta=fields
        f,d,w=self.f,self.grad,self.w
        sigma=[None]*3
        common=herm(self.t)
        for i,j,k in CYCLIC:
            a=-1j*self.adj@(weighted(d[j],w*so[i])-weighted(d[i],w*so[j]))
            sigma[k]=herm(a+self.adj@weighted(f,w*spin[k]))
            b=-1j*self.dg[i]@weighted(d[j],w*vort[k])
            common=common+b+b.conj().T
        hs=pauli(sigma)
        out=[]
        for v,gap,vgrad,chem in zip(scalar,delta,grad,mu):
            a=self.adj@sum(weighted(dx,w*y) for dx,y in zip(d,vgrad))
            h=common+a+a.conj().T+self.adj@weighted(f,w*(v-chem))
            h=herm(xp.kron(xp.eye(2),h)+hs)
            pair=xp.kron(xp.eye(2),self.adj@weighted(f,w*gap))
            out.append(blocks(h,pair,pair.conj().T,-self.reverse(h)))
        return xp.stack(out)

    def conserve_jy(self,h,x):
        # Minimum Frobenius correction to H in the subspace with zero
        # instantaneous work and zero change to either particle-number rate.
        def tangent(a):
            y=a@x
            return -1j*(y-y.conj().transpose(0,2,1))
        def inner(a,b):return np.vdot(a,b).real
        j=self.jy
        zero=np.zeros_like(j)
        k=tangent(np.block([[j,zero],[zero,-self.reverse(j)]]))
        drive=inner(h,k)
        energy=tangent(h)
        def remove(v,u):
            norm=inner(u,u)
            if norm>1.e-24:v-=u*(inner(v,u)/norm)
        n=2*self.n
        for q in (0,1):
            num=np.zeros_like(x[q])
            num[:n,n:]=-2j*x[q,:n,n:]
            num[n:,:n]=num[:n,n:].conj().T
            remove(k[q],num)
            remove(energy[q],num)
        remove(k,energy)
        norm=inner(k,k)
        if norm<1.e-20:raise ArithmeticError('singular Jy constraint')
        correction=k*(drive/norm)
        self.max_correction=max(getattr(self,'max_correction',0.),float(abs(correction).max()))
        return h-correction

    def step(self,s,mu,dt,constrain=False):
        def rate(x):
            h=self.matrices(self.fields(x)[2],mu)
            if constrain:h=self.conserve_jy(h,x)
            a=h@x
            return (-1j/HBARC)*(a-a.conj().transpose(0,2,1))
        k1=rate(s)
        k2=rate(s+dt*k1/2)
        k3=rate(s+dt*k2/2)
        k4=rate(s+dt*k3)
        return s+dt/6*(k1+2*k2+2*k3+k4)

    def record(self,s,t):
        energy,rho,_=self.fields(s)
        mass=rho.sum(axis=0)*self.w
        x,z=self.x,self.z
        jy=sum(np.vdot(self.jy,u[:2*self.n,:2*self.n]).real for u in s)
        def centroid(q):
            weight=mass*(np.sign(z)*q+1)*.5
            return [float(weight@v/weight.sum()) for v in (x,z)]
        l,r=centroid(-1),centroid(1)
        return np.array([t,*(rho@self.w),energy,*l,*r,l[0]-r[0],mass@(x*z),jy,
                         mass@x/mass.sum(),mass@z/mass.sum()]),rho

def prepare(c):
    if not (2<=c['nr']<=3 and 4<=c['nz']<=8 and c['nz']%2==0 and
            0<=abs(c['b_fm'])<2*c['nr']*c['dr'] and c['wave_number']>0
            and c['angular_samples']>=32 and c['pair_phase']==[0,0]):
        raise ValueError('small, equal-gauge, identical ion test only')
    g=Axial(c['nr'],c['nz'],c['dr'],(c['N'],c['Z']),dz=c['dz'],regulator=c['regulator'])
    big,blocks,mu,_=incoming(g,c)
    lab=AngularTD(big,c['angular_samples'])
    return lab,np.stack([lab.lift(sp) for sp in blocks]),mu,blocks

HEADER='t N Z E xL zL xR zR dx xz Jy xcm zcm'

def run(c,dest):
    start=time.perf_counter()
    constrain=c.get('constrain_jy',False)
    if type(constrain) is not bool:raise ValueError('constrain_jy must be boolean')
    if c['dt']<=0 or type(c['steps']) is not int or c['steps']<1 or c['stride']<1:raise ValueError('time grid')
    lab,initial,mu,_=prepare(c)
    g=lab.grid
    s,scale=lab.displace(initial,c['b_fm'])
    dest.mkdir(parents=True)
    rows=[]
    with (dest/'trace.dat').open('w',buffering=1) as stream:
        print('# '+HEADER,file=stream)
        for i in range(c['steps']+1):
            if i%c['stride']==0 or i==c['steps']:
                row,rho=lab.record(s,i*c['dt'])
                rows.append(row)
                print(*row,file=stream)
                if (not np.isfinite(row).all() or max(abs(row[1:3]-g.numbers))>1.e-5
                        or abs(row[3]-rows[0][3])>.02):raise ArithmeticError(row)
                np.savez(dest/('density%d.npz'%i),rho=rho.reshape(2,lab.count,-1),phi=lab.phi,
                         shape=g.shape,r=g.r,z=g.z)
                print(i,row[3],row[8],row[10],time.perf_counter()-start,flush=True)
            if i<c['steps']:s=lab.step(s,mu,c['dt'],constrain)
    idem=np.max(abs(s@s-s))
    if not idem<1.e-4:raise ArithmeticError(idem)
    record=dict(card=c,method='angular-rk4',folded=False,dt=c['dt'],steps=c['steps'],start=0,
                nphi=lab.count,H_dimension=4*lab.n,rss_MiB=peak_rss_mib(),seconds=time.perf_counter()-start,
                translation_fm=scale,projector=idem,initial=rows[0].tolist(),final=rows[-1].tolist(),
                max_change=np.max(abs(np.array(rows)-rows[0]),axis=0).tolist())
    if constrain:
        record.update(method='angular-rk4-Jy',max_correction_MeV=lab.max_correction)
        if record['max_change'][10]>1.e-7:raise ArithmeticError('Jy drift')
    (dest/'summary.json').write_text(json.dumps(record,indent=2,allow_nan=False))

if __name__=='__main__':
    run(json.loads(Path(sys.argv[1]).read_text()),Path(sys.argv[2]))
