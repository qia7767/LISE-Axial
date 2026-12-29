"""Orthogonal embedding of translated, boosted static single-nucleus HFB projectors."""
import sys,json,time,os,itertools
from pathlib import Path
import numpy as np
from scipy.linalg import block_diag
from scipy.special import eval_hermite,factorial
from shell_static import space,chi
from run import peak_rss_mib

def prepare(a,source,weighted=False):
    c=json.loads(source.read_text())
    x=np.load(source.with_suffix(".npy"))
    assert c["length"]==a.length and c["scheme"]=="match"
    a.grid.g=1/(1/c["g"]+chi(a,c["A"])-c["chi"])
    xyz=a.xyz
    F=a.f
    w=a.w
    N=c["N"]
    ell=a.length
    basis=[b for b in itertools.product(range(N+1),repeat=3) if sum(b)<=N]
    def project(sign):
        def ho(x,n):
            t=x/ell
            return eval_hermite(n,t)*np.exp(-t*t/2)/np.sqrt(ell*np.sqrt(np.pi)*2**n*factorial(n))
        X,Y,Z=xyz
        wave=np.stack([ho(X-sign*.5,i)*ho(Y,j)*ho(Z-sign*3.5,k) for i,j,k in basis],axis=1)
        return F.T@((w*np.exp(-1j*sign*.22*Z))[:,None]*wave)
    mat=np.hstack([project(s) for s in (-1,1)])
    if weighted:
        n=len(basis)
        D=x[:,:2*n,:2*n].sum(axis=0)
        W=(D[:n,:n]+D[n:,n:]).real+.001*np.eye(n)
        mat=mat@block_diag(W,W)
    u,s,v=np.linalg.svd(mat,full_matrices=False)
    if len(s)!=mat.shape[1] or s.min()<1e-7:raise ValueError(s)
    U=u@v
    d=2*a.n
    out=np.zeros((2,2*d,2*d),complex)
    out[:,d:,d:]=np.eye(d)
    centers=[]
    for half in np.hsplit(U,2):
        p=np.kron(np.eye(2),half)
        M=block_diag(p,p.conj())
        delta=x.copy()
        delta[:,p.shape[1]:,p.shape[1]:]-=np.eye(p.shape[1])
        out+=M@delta@M.conj().T
        rho=p@x[:,:p.shape[1],:p.shape[1]].sum(axis=0)@p.conj().T
        den=np.sum(F*(F@(rho[:a.n,:a.n]+rho[a.n:,a.n:])).real,axis=1)
        centers.append([float((den*w)@t/c["A"]) for t in xyz])
    np.testing.assert_allclose(out@out,out,atol=1e-8,rtol=0)
    return out,centers,float(s.min())

def run(source,q,dev,steps,dt,weighted=False):
    t=time.perf_counter()
    c=json.loads(source.read_text())
    A=c["A"]
    a=space(A,2*c["N"]+1,q)
    x,centers,sv=prepare(a,source,weighted)
    xp=np
    mem=0
    if dev=="gpu":
        import cupy as xp
        sys.path.insert(0,"tools")
        from space_gpu import nvml
        usage=nvml()
        for k in ("f","adj","t","jy","rev","sign","harm","kernel","w"):
            setattr(a,k,xp.asarray(getattr(a,k)))
        for k in ("dg","grad"):setattr(a,k,[xp.asarray(y) for y in getattr(a,k)])
        x=xp.asarray(x)
    elif dev!="cpu":raise ValueError(dev)
    d=2*a.n
    series=[]
    checks=[]
    for i in range(steps+1):
        if i:x=a.step(x,[0.,0.],dt)
        series.append(float(sum(xp.vdot(a.jy,y[:d,:d]).real for y in x)))
        if i%10==0 and dev=="gpu":mem=max(mem,usage(os.getpid()))
        if i%100==0 or i==steps:
            e,rho,_=a.fields(x)
            nz=(rho@a.w).tolist()
            np.testing.assert_allclose(nz,[2*(A-8),16],rtol=0,atol=1e-5)
            checks.append(dict(step=i,E=float(e),NZ=nz,projector=float(abs(x@x-x).max())))
    return dict(weighted=weighted,source=c,A=A,device=dev,g=a.grid.g,q=q,dt=dt,steps=steps,centers=centers,sv=sv,
                jy=series,drift=max(abs(np.array(series)-series[0])),checks=checks,seconds=time.perf_counter()-t,
                rss=peak_rss_mib(),gpu=mem)
if __name__=="__main__":
    src,q,dev,steps,dt,out=sys.argv[1:7]
    result=run(Path(src),int(q),dev,int(steps),float(dt),"weighted" in sys.argv[7:])
    Path(out).write_text(json.dumps(result,allow_nan=False))
    print(result["drift"],result["seconds"])
