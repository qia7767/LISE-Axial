"""Spin saturated self-consistent TDHF test in complete Cartesian HO shells."""
import numpy as np,itertools,time,json,sys
from scipy.special import eval_hermite,factorial
from axial import B,HBARC,bulk
from run import peak_rss_mib

def run(A,N,q,cut,steps=40,dt=.1,full=None,length=2.4):
    start=time.perf_counter()
    nodes,weights=np.polynomial.legendre.leggauss(q)
    r=(nodes+1)*8
    phi=np.arange(2*q)*np.pi/q
    R,U,P=np.meshgrid(r,nodes,phi,indexing="ij")
    w=(8*weights[:,None,None]*weights[None,:,None]*R**2*np.pi/q).ravel()
    X,Y,Z=[v.ravel() for v in (R*np.sqrt(1-U*U)*np.cos(P),R*np.sqrt(1-U*U)*np.sin(P),R*U)]
    basis=[b for b in itertools.product(range(N+1),repeat=3) if sum(b)<=N and (not cut or b[2]<N)]
    def ho(x,n):
        t=x/length
        return eval_hermite(n,t)*np.exp(-t*t/2)/np.sqrt(length*np.sqrt(np.pi)*2**n*factorial(n))
    F=np.stack([ho(X,i)*ho(Y,j)*ho(Z,k) for i,j,k in basis],axis=1)
    d=len(basis)
    lower=np.zeros((3,d,d))
    for i,b in enumerate(basis):
        for j,x in enumerate(b):
            if x:lower[j,basis.index(tuple(np.array(b)-np.eye(3,dtype=int)[j])),i]=np.sqrt(x)
    T=B/(2*length**2)*(np.diag([2*sum(b)+3 for b in basis])-sum(a@a+(a@a).T for a in lower))
    J=-1j*(lower[2].T@lower[0]-lower[0].T@lower[2])
    def init(num):
        cols=[]
        for sign in (-1,1):
            x,z=X-sign*.5,Z-sign*3.5
            packet=np.exp(-(x*x+Y*Y+z*z)/(2*1.7**2)-1j*sign*.22*Z)
            for p in [1,x,Y,z,x*Y,x*z][:num//2]:
                cols.append(F.T@(w*p*packet))
        return np.linalg.qr(np.stack(cols,axis=1))[0]
    sizes=[A-8,8]
    C=np.hstack([init(n) for n in sizes])
    if full:
        from shell_full import evolve
        grad=[]
        for axis in range(3):
            grad.append(np.stack([np.prod([((np.sqrt(2*n)*ho(x,n-1) if n else 0)-x/length*ho(x,n))/length
                if j==axis else ho(x,n) for j,(x,n) in enumerate(zip((X,Y,Z),b))],axis=0) for b in basis],axis=1))
        if callable(full):return full(F,grad,T,J,w,r,nodes,phi,N,basis,X,Y,Z,length)
        return evolve(C,sizes,F,grad,T,J,w,r,nodes,phi,N,steps,dt,full,start)
    def rhs(c,record=False):
        a,b=np.split(c,[sizes[0]],axis=1)
        rho=[2*(abs(F@v)**2).sum(axis=1) for v in (a,b)]
        vol,un,up=bulk(*rho)
        h=[T+F.T@((u*w)[:,None]*F) for u in (un,up)]
        y=np.hstack([m@v for m,v in zip(h,(a,b))])
        if record:
            return [2*np.vdot(c,J@c).real,2*np.vdot(c,T@c).real+w@vol,
                    max(np.linalg.norm(v.conj().T@v-np.eye(v.shape[1])) for v in (a,b)),
                    4*np.vdot(J@c,y).imag/HBARC]
        return -1j*y/HBARC
    log=[rhs(C,True)]
    for _ in range(steps):
        k=rhs(C);l=rhs(C+dt*k/2);m=rhs(C+dt*l/2);n=rhs(C+dt*m)
        C=C+dt*(k+2*l+2*m+n)/6
        log.append(rhs(C,True))
    arr=np.array(log)
    return dict(A=A,N=N,q=q,cut=cut,dt=dt,steps=steps,dim=d,log=log,
                drift=max(abs(arr[:,0]-arr[0,0])),norm=max(arr[:,2]),
                energy=max(abs(arr[:,1]-arr[0,1])),seconds=time.perf_counter()-start,rss=peak_rss_mib())
if __name__=="__main__":
    A,N,q,cut=map(int,sys.argv[1:5])
    result=run(A,N,q,cut,int(sys.argv[6]),float(sys.argv[7]),sys.argv[5]) if len(sys.argv)>5 else run(A,N,q,cut)
    print(json.dumps(result,allow_nan=False))
