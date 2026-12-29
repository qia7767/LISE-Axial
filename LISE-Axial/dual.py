"""Calibrated two-centre and complete shell benchmarks."""
import sys,json,os,time
from pathlib import Path
import numpy as np
from scipy.linalg import block_diag
from scipy.optimize import least_squares
from scipy.special import eval_hermite,factorial
from shell_static import space,chi
from axial import B
from run import peak_rss_mib

def ho(x,n,length=1.8):
    y=x/length
    return eval_hermite(n,y)*np.exp(-y*y/2)/np.sqrt(length*np.sqrt(np.pi)*2**n*factorial(n))

def make(A,N,q):
    a=space(A,N or 5,q,length=float(os.environ.get("HO_LENGTH",1.8)) if N else 1.8)
    if N:
        centers=[(np.zeros(3),np.array(a.basis))]
        return a,centers,None
    # Real localized oscillator functions and symmetric orthonormalization.
    idx=np.array([b for b in a.basis if sum(b)<=3])
    centers=[(s*np.array([.5,0,3.5]),idx) for s in [-1,1]]
    cols=[]
    for c,I in centers:
        for b in I:
            f=[ho(x-y,n) for x,y,n in zip(a.xyz,c,b)]
            g=[]
            for i,(x,y,n) in enumerate(zip(a.xyz,c,b)):
                der=(np.sqrt(2*n)*ho(x-y,n-1) if n else 0)/1.8-(x-y)*f[i]/1.8**2
                g.append(der*f[(i+1)%3]*f[(i+2)%3])
            cols.append([f[0]*f[1]*f[2],*g])
    F,*G=np.stack(cols,axis=-1)
    e,u=np.linalg.eigh(F.T@(F*a.w[:,None]))
    assert e.min()>1e-6
    S=(u/np.sqrt(e))@u.T
    a.f=F@S
    a.adj=a.f.T
    a.grad=[v@S for v in G]
    a.dg=[v.T for v in a.grad]
    a.n=d=len(e)
    a.t=B*sum(v.T@(a.w[:,None]*v) for v in a.grad)
    a.rev=np.r_[d:2*d,0:d]
    a.sign=np.repeat([1.,-1.],d)
    L=-1j*a.adj@(a.w[:,None]*(a.xyz[2][:,None]*a.grad[0]-a.xyz[0][:,None]*a.grad[2]))
    a.jy=np.kron(np.eye(2),(L+L.conj().T)/2)+np.kron([[0,-.5j],[.5j,0]],np.eye(d))
    return a,centers,S

def prepare(A,N,q):
    a,centers,S=make(A,N,q)
    src=Path(f"validation/shell/cpu/{A}-2-match.json")
    x=np.load(src.with_suffix(".npy"))
    c=json.loads(src.read_text())
    a.grid.g=1/(1/c["g"]+chi(a,A)-c["chi"])
    idx=np.array([b for b in a.basis if sum(b)<=2])
    n=len(idx)
    D=x[:,:2*n,:2*n].sum(axis=0)
    D=(D[:n,:n]+D[n:,n:]).real
    W=D+.001*np.eye(n)
    t,w=np.polynomial.legendre.leggauss(96)
    t,w=t*20,w*20
    ops=[a.adj@((v*a.w)[:,None]*a.f) for v in a.xyz]
    ops.extend([-1j*(a.adj@(a.w[:,None]*v)) for v in a.grad])
    def build(y,weighted=True):
        parts=[]
        for sign in (-1,1):
            out=[]
            for center,I in centers:
                m=1
                for i,(b,k) in enumerate(zip([y[0],0,y[1]],[y[2],0,y[3]])):
                    f=np.stack([ho(t-center[i],l,a.length) for l in range(I[:,i].max()+1)])
                    v=np.stack([ho(t-sign*b,l) for l in range(3)])
                    z=(f*(w*np.exp(-1j*sign*k*t)))@v.T
                    m=m*z[I[:,i,None],idx[:,i]]
                out.append(m)
            p=np.vstack(out)
            if S is not None:p=S@p
            parts.append(p@W if weighted else p)
        u,s,v=np.linalg.svd(np.hstack(parts),full_matrices=False)
        assert s.min()>1e-9
        return np.hsplit(u@v,2)
    def obs(p):
        rho=p@D@p.conj().T
        return np.array([np.sum(rho.T*m).real/A for m in ops])
    z0=float(os.environ.get("SEPARATION",7))/2
    def err(y):
        z=obs(build(y)[1])
        return (z[[0,2,3,5]]-[.5,z0,0,-.22])*[1,1,5,5]
    y0=[.5,z0,0,.22]
    fit=least_squares(err,y0,bounds=([0,2,-.3,.05],[2,6,.3,.6]),gtol=1e-10,max_nfev=35)
    d=2*a.n
    vac=np.zeros((2,2*d,2*d),complex)
    vac[:,d:,d:]=np.eye(d)
    def measure(y,weighted):
        state=vac.copy()
        isolated=boost=0
        stats=[]
        for p in build(y,weighted):
            r=obs(p)
            stats.append(r.tolist())
            boost+=A*B*np.sum(r[3:]**2)
            h=np.kron(np.eye(2),p)
            M=block_diag(h,h.conj())
            dx=x.copy()
            dx[:,2*n:,2*n:]-=np.eye(2*n)
            part=M@dx@M.conj().T
            isolated+=a.fields(vac+part)[0]
            state+=part
        total=a.fields(state)[0]
        assert abs(state@state-state).max()<1e-8
        return state,dict(input=list(y),actual=stats,E=total,boost=boost,interaction=total-isolated,
                         excess=isolated-boost-2*c["E"])
    _,base=measure(y0,False)
    _,weighted=measure(y0,True)
    state,cal=measure(fit.x,True)
    return a,state,dict(target_z=2*z0,length=a.length,base=base,weighted=weighted,cal=cal,g=a.grid.g,error=max(abs(fit.fun)))

def unitary(a,x,dt,xp):
    """Second-order exponential midpoint with a predicted half-step."""
    from axial import HBARC
    def advance(y,h):
        H=a.matrices(a.fields(y)[2],[0.,0.])
        result=[]
        for v,m in zip(x,H):
            e,u=xp.linalg.eigh(m)
            U=(u*xp.exp((-1j*h/HBARC)*e))@u.conj().T
            result.append(U@v@U.conj().T)
        return xp.stack(result)
    return advance(advance(x,dt/2),dt)

def run(A,N,q,dev,steps):
    start=time.perf_counter()
    a,x,r=prepare(A,N,q)
    prep=time.perf_counter()-start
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
    dt=float(os.environ.get("DUAL_DT",.2))
    method=os.getenv("DUAL_METHOD","rk4")
    if method not in ("rk4","unitary"):raise ValueError(method)
    js=[]
    checks=[]
    for i in range(steps+1):
        if i:x=unitary(a,x,dt,xp) if method=="unitary" else a.step(x,[0.,0.],dt)
        js.append(float(sum(xp.vdot(a.jy,y[:2*a.n,:2*a.n]).real for y in x)))
        if i%10==0 or i==steps:
            if dev=="gpu":mem=max(mem,usage(os.getpid()))
            e,rho,_=a.fields(x)
            checks.append([i,float(e),float(abs(x@x-x).max()),*(rho@a.w).tolist()])
            if not np.isfinite(checks[-1]).all() or not np.isfinite(js[-1]):
                raise FloatingPointError(f"nonfinite at step {i}")
            if i%100==0:
                print(i,js[-1],checks[-1],time.perf_counter()-start,flush=True)
    r.update(method=method,dt=dt,jy=js,checks=checks,drift=max(abs(np.array(js)-js[0])),seconds=time.perf_counter()-start,
             prep=prep,rss=peak_rss_mib(),gpu=mem,A=A,N=N,q=q,dev=dev,steps=steps)
    return r
if __name__=="__main__":
    A,N,q,dev,steps,out=sys.argv[1:]
    r=run(int(A),int(N),int(q),dev,int(steps))
    Path(out).write_text(json.dumps(r,allow_nan=False))
    print(r["error"],r["drift"],r["seconds"])
