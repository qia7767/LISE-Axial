"""Group equal upper-spin dimensions across both species and both z parities.
Zero padding on the lower spin channel keeps the two spin strides identical.
"""
import cupy as cp
from axial import multiply as mm, HBARC, RHO,DR,DZ,JR,JZ,SPIN,CURL,PAIR


def tr(x):
    return x.swapaxes(-1,-2)


def dot(x,y):
    return (x*y).sum(axis=-1)


def sand(a,v,b):
    return mm(tr(a),v[:,:,None]*b)


class Group:
    def __init__(self,blocks,indices):
        self.ids=indices
        self.p=p=blocks[indices[0]].split
        self.size=len(indices)
        def stack(values):
            arrays=[]
            for x in values:
                if x.shape[1]>p:raise ValueError('unexpected spin ordering')
                if x.shape[1]<p:
                    x=cp.pad(x,((0,0),(0,p-x.shape[1])))
                arrays.append(x)
            return cp.stack(arrays*2)
        self.basis=[]
        for j in range(2):
            self.basis.append([stack([blocks[i].comp[j][k] for i in indices]) for k in (1,2,3)]+
                              [cp.stack([blocks[i].comp[j][4] for i in indices]*2)])
        self.minus=stack([blocks[i].minus for i in indices])
        self.plus=stack([blocks[i].plus for i in indices])
        self.t=cp.stack([cp.diag(cp.pad(blocks[i].t,(0,2*p-blocks[i].size))) for i in indices]*2)

    def pack(self,s):
        p=self.p
        y=cp.zeros((2*self.size,4*p,4*p),dtype=cp.complex128)
        for j,x in enumerate([sp[i] for sp in s for i in self.ids]):
            n=len(x)//2
            for a in range(2):
                for b in range(2):
                    y[j,2*p*a:2*p*a+n,2*p*b:2*p*b+n]=x[n*a:n*(a+1),n*b:n*(b+1)]
        return y

    def unpack(self,y,s):
        p=self.p
        for j,x in enumerate([sp[i] for sp in s for i in self.ids]):
            n=len(x)//2
            for a in range(2):
                for b in range(2):
                    x[n*a:n*(a+1),n*b:n*(b+1)]=y[j,2*p*a:2*p*a+n,2*p*b:2*p*b+n]

    def density(self,x):
        p=self.p
        d=cp.zeros((2*self.size,8,self.minus.shape[1]),dtype=cp.complex128)
        real=cp.ascontiguousarray(x[:,:2*p,:2*p].real)
        imag=cp.ascontiguousarray(x[:,:2*p,:2*p].imag)
        for j,(f,fr,fz,az) in enumerate(self.basis):
            s=slice(j*p,(j+1)*p)
            a=mm(f,real[:,s,s])
            density=2*dot(a,f)
            d[:,RHO]+=density
            d[:,DR]+=4*dot(a,fr)
            d[:,DZ]+=4*dot(a,fz)
            d[:,JR]+=az*density
            d[:,PAIR]-=dot(mm(f,x[:,s,2*p+j*p:3*p+j*p]),f)
            d[:,CURL]+=4*dot(mm(fr,imag[:,s,s]),fz)
        (u,_,uz,_),(v,_,vz,_)=self.basis
        cross=real[:,:p,p:]
        a,b=mm(u,cross),mm(v,tr(cross))
        d[:,JR]+=2*(dot(a,vz)-dot(b,uz))
        d[:,JZ]+=2*(dot(b,self.minus)-dot(a,self.plus))
        d[:,SPIN]-=4*dot(mm(u,imag[:,:p,p:]),v)
        return d.reshape(2,self.size,8,-1).sum(axis=1)

    def rate(self,x,weighted):
        p=self.p
        fields=cp.broadcast_to(weighted[:,None,:,:],(2,self.size,*weighted.shape[1:])).reshape(2*self.size,8,-1)
        v,vr,vz,wr,wz,spin,curl=[fields[:,j].real for j in range(7)]
        h=self.t.astype(cp.complex128)
        delta=cp.zeros_like(h)
        for j,(f,fr,fz,az) in enumerate(self.basis):
            s=slice(j*p,(j+1)*p)
            a=mm(tr(f),vr[:,:,None]*fr+vz[:,:,None]*fz)
            b=sand(fz,curl,fr)
            h[:,s,s]+=sand(f,v+az*wr,f)+a+tr(a)-1j*(b-tr(b))
            delta[:,s,s]=sand(f,fields[:,PAIR],f)
        (u,_,uz,_),(d,_,dz,_)=self.basis
        mix=.5*(sand(u,wr,dz)-sand(uz,wr,d)+sand(self.minus,wz,d)-sand(u,wz,self.plus))
        mix=mix-1j*sand(u,spin,d)
        h[:,:p,p:]=mix
        h[:,p:,:p]=tr(mix).conj()
        a=cp.concatenate((cp.concatenate((h,delta),axis=2),
                          cp.concatenate((tr(delta).conj(),-h.conj()),axis=2)),axis=1)
        y=mm(a,x)
        return (-1j/HBARC)*(y-tr(y).conj())


def build(g,states,mu,dt):
    sizes=sorted({b.split for b in g.blocks})
    groups=[Group(g.blocks,[i for i,b in enumerate(g.blocks) if b.split==p]) for p in sizes]
    chem=cp.asarray(mu)[:,None]
    def rates(s):
        d=sum(b.density(x) for b,x in zip(groups,s))
        f,_=g.functional(d,0.,energy=False)
        f[:,RHO]-=chem
        weighted=f*g.w
        return [b.rate(x,weighted) for b,x in zip(groups,s)]
    def advance():
        s=[b.pack(states) for b in groups]
        def shift(a,t):return [x+t*y for x,y in zip(s,a)]
        k1=rates(s)
        k2=rates(shift(k1,dt/2))
        k3=rates(shift(k2,dt/2))
        k4=rates(shift(k3,dt))
        for b,x,a,y,z,w in zip(groups,s,k1,k2,k3,k4):
            b.unpack(x+(dt/6)*(a+2*y+2*z+w),states)
    return advance
