"""Real HO spatial basis, spinors and time-reversed hole representation."""
import sys,os,time,math
import numpy as np
from types import SimpleNamespace
from scipy.special import lpmv
from axial import E2,coupling
from offaxis import AngularTD
from run import peak_rss_mib
class Shell(AngularTD):
    def hartree(self,p):
        b=self.harm
        a=(p*self.w).reshape(len(self.rad),-1)@b
        return (((self.kernel@a.T[:,:,None])[:,:,0].T)@b.T).ravel()

def evolve(C,sizes,F,grad,T,J,w,r,u,phi,N,steps,dt,dev,start,build_only=False):
    xp=np
    mem=0
    if dev=="gpu":
        import cupy as xp
        sys.path.insert(0,"tools")
        from space_gpu import nvml
        usage=nvml()
    elif dev!="cpu":raise ValueError(dev)
    a=Shell.__new__(Shell)
    a.n=d=len(T)
    a.grid=SimpleNamespace(g=coupling(1.5,"legacy"))
    a.rad=r
    a.w=xp.asarray(w)
    a.t=xp.asarray(T)
    a.f=xp.asarray(F)
    a.adj=a.f.T
    a.grad=[xp.asarray(g) for g in grad]
    a.dg=[g.T for g in a.grad]
    a.rev=xp.asarray(np.r_[d:2*d,0:d])
    a.sign=xp.asarray(np.repeat([1.,-1.],d))
    a.jy=xp.asarray(np.kron(np.eye(2),J)+np.kron([[0,-.5j],[.5j,0]],np.eye(d)))
    harmonics=[]
    kernels=[]
    lo=np.minimum.outer(r,r)
    hi=np.maximum.outer(r,r)
    for l in range(2*N+1):
        for m in range(-l,l+1):
            k=abs(m)
            scale=math.sqrt((2*l+1)*math.factorial(l-k)/math.factorial(l+k)*(2 if k else 1)/(4*np.pi))
            harmonics.append((scale*lpmv(k,l,u)[:,None]*(np.cos(k*phi) if m>=0 else np.sin(k*phi))).ravel())
            kernels.append(E2*4*np.pi/(2*l+1)*(lo/hi)**l/hi)
    a.harm=xp.asarray(np.stack(harmonics,axis=1))
    a.kernel=xp.asarray(np.stack(kernels))
    if build_only:return a
    states=[]
    for v in np.split(C,[sizes[0]],axis=1):
        h=v.shape[1]
        y=np.linalg.qr(v,mode="complete")[0]
        occ=np.zeros(d)
        occ[:h]=1
        occ[h-1:h+1]=[.9,.1]
        rho=np.kron(np.eye(2),(y*occ)@y.conj().T)
        pair=np.kron(np.eye(2),(y*np.sqrt(occ*(1-occ)))@y.T)
        states.append(np.block([[rho,pair],[pair.conj().T,np.eye(2*d)-rho.conj()]]))
    x=xp.asarray(np.stack(states))
    log=[]
    for i in range(steps+1):
        if i:x=a.step(x,[0.,0.],dt)
        j=sum(xp.vdot(a.jy,b[:2*d,:2*d]).real for b in x)
        log.append(float(j))
        if i in [0,steps]:
            energy,_,fields=a.fields(x)
            vals=[float(energy),float(abs(x@x-x).max()),float(abs(fields[-1]).max()),*[float(xp.trace(b[:2*d,:2*d]).real) for b in x]]
            if i==0:first=vals
        if dev=="gpu" and i%10==0:mem=max(mem,usage(os.getpid()))
    return dict(A=sum(sizes),N=N,d=d,q=len(r),dt=dt,device=dev,steps=steps,initial=first,last=vals,jy=log,
                drift=max(abs(np.array(log)-log[0])),seconds=time.perf_counter()-start,rss=peak_rss_mib(),gpu=mem)
