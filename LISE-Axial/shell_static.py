"""Self-consistent HFB in complete oscillator shells, time-even initial field."""
import numpy as np,sys,time,json
from scipy.optimize import brentq
from shell_td import run
from shell_full import evolve
from axial import coupling,B
from run import peak_rss_mib
from pathlib import Path

def space(A,N,q,dev="cpu",length=1.8):
    def build(F,grad,T,J,w,r,u,phi,N,basis,X,Y,Z,length):
        a=evolve(None,None,F,grad,T,J,w,r,u,phi,N,0,0,dev,0,True)
        a.basis=basis
        a.xyz=X,Y,Z
        a.length=length
        return a
    return run(A,N,q,0,full=build,length=length)

def chi(a,A):
    f=1/(1+np.exp((np.linalg.norm(a.xyz,axis=0)-1.14*A**(1/3))/.52))
    e,u=np.linalg.eigh(a.t)
    m=u.T@(a.adj@((f*a.w)[:,None]*a.f))@u
    return np.sum(m**2/(e[:,None]+e+10))/(a.w@f**2)

def project(h,num):
    n=len(h)//2
    def fill(mu):
        y=h.copy()
        y.flat[::len(y)+1]+=np.repeat([-mu,mu],n)
        _,u=np.linalg.eigh(y)
        v=u[:,:n]
        return v@v.conj().T
    def err(mu):return np.trace(fill(mu)[:n,:n]).real-num
    mu=brentq(err,-150.,150.,xtol=1e-11)
    x=fill(mu)
    if abs(np.trace(x[:n,:n])-num)>1e-6:raise ArithmeticError("number")
    return mu,x

def solve(A,N,q,scheme):
    t=time.perf_counter()
    a=space(A,N,q)
    n=a.n
    value=chi(a,A)
    ref=chi(space(A,3,q),A)
    if scheme=="match":a.grid.g=1/(1/a.grid.g+value-ref)
    elif scheme!="fixed":raise ValueError(scheme)
    f=1/(1+np.exp((np.linalg.norm(a.xyz,axis=0)-1.14*A**(1/3))/.52))
    z=np.zeros((3,len(f)))
    h=a.matrices(([-50*f,-45*f],[z,z],z,z,z,[2*f,2*f]),[0,0])
    hist=[]
    for it in range(180):
        mu,x=zip(*(project(y,m) for y,m in zip(h,[A-8,8])))
        x=np.stack(x)
        energy,rho,fields=a.fields(x)
        new=a.matrices(fields,[0,0])
        diff=new-h
        res=abs(diff).max()
        if res<1e-7:break
        hist=(hist+[(h+.28*diff,diff.ravel())])[-9:]
        r=np.stack([b for _,b in hist])
        m=(r@r.conj().T).real
        weights=np.linalg.solve(m+np.eye(len(m))*np.trace(m)*1e-13,np.ones(len(m)))
        h=sum(w*y for w,(y,_) in zip(weights/weights.sum(),hist))
    else:raise ArithmeticError(res)
    H=new.copy()
    for y,m in zip(H,mu):y.flat[::len(y)+1]+=np.repeat([-m,m],2*n)
    comm=abs(H@x-x@H).max()
    np.testing.assert_allclose(rho@a.w,[A-8,8],rtol=0,atol=1e-7)
    assert comm<1e-6 and abs(x@x-x).max()<1e-9
    report=dict(length=a.length,A=A,N=N,q=q,scheme=scheme,g=a.grid.g,chi=value,E=energy,mu=mu,
                gap=abs(fields[-1]).max(axis=1).tolist(),numbers=(rho@a.w).tolist(),
                iterations=it+1,res=res,comm=comm,seconds=time.perf_counter()-t,rss=peak_rss_mib())
    return report,x
if __name__=="__main__":
    A,N,q=map(int,sys.argv[1:4])
    report,x=solve(A,N,q,sys.argv[4])
    p=Path(sys.argv[5])
    np.save(p.with_suffix(".npy"),x)
    p.write_text(json.dumps(report,allow_nan=False,indent=2))
    print(report)
