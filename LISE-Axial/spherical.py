"""Joint cutoff HFB for each incoming nucleus and the doubled reaction box."""
import numpy as np
from axial import Axial,B
from solver import scf,rotate
from stages import half_box_map
from offaxis import AngularTD

def restrict(g,k,m):
    g.g=1/(1/230.+k/(4*np.pi**2*B))
    g.ragged=True
    keep=[]
    for b in g.blocks:
        mask=(b.t<=B*k*k)&(b.m+(np.arange(b.size)>=b.split)<=m)
        if not mask.any():continue
        u,d=mask[:b.split],mask[b.split:]
        b.indices=np.flatnonzero(mask)
        b.t=b.t[mask]
        b.size=len(b.t)
        b.split=int(u.sum())
        b.minus,b.plus=b.minus[:,u],b.plus[:,d]
        b.comp=[(sl,f[:,sel],fr[:,sel],fz[:,sel],az) for (_,f,fr,fz,az),sel,sl in
                zip(b.comp,(u,d),(slice(0,b.split),slice(b.split,None)))]
        keep.append(b)
    g.blocks=keep
    return g

def incoming_joint(c):
    nr,nz=c['nr'],c['nz']
    k,m=c['kmax'],c['mmax']
    if not 0<k<=np.pi/max(c['dr'],c['dz']) or m<0 or c['pair_phase']!=[0,0]:raise ValueError(c)
    def grid(t):
        return restrict(Axial(nr,nz*t,c['dr'],(c['N']*t,c['Z']*t),dz=c['dz'],regulator='cylinder'),k,m)
    g,big=grid(1),grid(2)
    seed,mu,log=scf(g,limit=180)
    u,_=half_box_map(nz)
    result=[[],[]]
    sv=1.
    for i,b in enumerate(big.blocks):
        vac=np.diag(np.repeat([0.,1.],b.size))
        if i>=len(g.blocks):
            for sp in result:sp.append(vac.astype(complex))
            continue
        a=g.blocks[i]
        r,j=np.divmod(b.indices,2*nz)
        s,l=np.divmod(a.indices,nz)
        raw=np.hstack([v[j[:,None],l]*(r[:,None]==s) for v in np.hsplit(u,2)])
        left,sigma,right=np.linalg.svd(raw,full_matrices=False)
        if len(sigma)!=2*a.size or min(sigma)<1.e-6:raise ValueError('projection rank')
        sv=min(sv,float(min(sigma)))
        maps=np.hsplit(left@right,2)
        for q in range(2):
            x=vac.astype(complex)
            for side,o in enumerate(maps):
                y=rotate(seed[q][i],a.probe(g.w*g.z*c['wave_number']*(1-2*side),density=True),-1.)
                y-=np.diag(np.repeat([0.,1.],a.size))
                t=np.kron(np.eye(2),o)
                x+=t@y@t.T
            result[q].append(x)
    lab=AngularTD(big,c['angular_samples'],cutoff=(k,m))
    x=np.stack([lab.lift(sp) for sp in result])
    np.testing.assert_allclose(lab.fields(x)[0],sum(big.functional(*big.densities(result))[1].values()),atol=1.e-7,rtol=0)
    x,scale=lab.displace(x,c['b_fm'])
    return lab,x,mu,dict(g=g.g,iterations=len(log),residual=log[-1,-1],E=log[-1,1],min_overlap=sv,translation=scale)
