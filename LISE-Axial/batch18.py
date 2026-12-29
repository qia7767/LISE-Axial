"""Dedicated single-run backend for zero-field signed Omega blocks."""
import cupy as cp,numpy as np,os,subprocess,threading
from scipy.optimize import brentq
import signed
samples=[]
small_eigh=cp.linalg.eigh
def monitor():
    import time
    while True:
        for line in subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,used_memory","--format=csv,noheader,nounits"],text=True).splitlines():
            pid,mem=line.split(",")
            if int(pid)==os.getpid():samples.append(int(mem))
        time.sleep(.5)
def enable(g):
    threading.Thread(target=monitor,daemon=True).start()
    initial=cp.asarray(signed.initial(g))
    for key in ("r","z","w","coul","probe"):
        setattr(g,key,cp.asarray(getattr(g,key)))
    for b in g.blocks:
        b.comp=[(s,*(cp.asarray(a) for a in arrays)) for s,*arrays in b.comp]
        b.t,b.plus,b.minus=map(cp.asarray,(b.t,b.plus,b.minus))
    signed.initial=lambda g:initial.copy()
    signed.np=cp
    signed.occupy=occupy

def occupy(mats,target,guess,mode,m,temp,omega,ref,selected,rank,tol,cuda):
    assert mode in ("even","exact","efa") and not (temp or omega or cuda)
    groups={}
    for k,(n,a) in mats.items():groups.setdefault(n,[]).append(k)
    pack=[]
    for n,keys in groups.items():
        i=cp.arange(2*n)
        pack.append((n,keys,cp.stack([mats[k][1] for k in keys]),i,cp.where(i<n,-1.,1.)))
    def number(mu,save=False):
        total=0.
        states={}
        for n,keys,A,i,sign in pack:
            h=A.copy()
            h[:,i,i]+=sign*mu
            if 2*n<=96:
                e,u=small_eigh(h)
            else:
                e,u=map(cp.stack,zip(*(cp.linalg.eigh(x) for x in h)))
            f=cp.broadcast_to((i<n).astype(float),(len(keys),2*n)).copy()
            if mode!="even" and m in keys:
                v=u[keys.index(m),:,n:]
                j,score,width=rank,None,1
                if ref is not None:
                    weights=abs(ref@v)**2
                    if tol:
                        levels=e[keys.index(m),n:]
                        labels=cp.cumsum(cp.r_[cp.zeros(1,dtype=int),cp.diff(levels)>tol])
                        sums=cp.bincount(labels,weights=weights,minlength=n)
                        mask=labels==cp.argmax(sums)
                        j=int(cp.argmax(cp.where(mask,weights,-1)))
                        score,width=float(sums.max()),int(mask.sum())
                    else:j=int(cp.argmax(weights))
                if not 0<=j<n:raise ValueError("rank")
                selected[:]=[v[:,j].copy(),j,score,width]
                a,b=keys.index(m),keys.index(-1-m)
                f[a,n+j]=1
                f[b,n-1-j]=0
                if mode=="efa":
                    f[a,n+j]=f[a,n-1-j]=f[b,n-1-j]=f[b,n+j]=.5
            total+=cp.sum(cp.sum(u[:,:n,:]**2,axis=1)*f)
            if save:
                x=(u*f[:,None,:])@u.swapaxes(1,2)
                for k,y in zip(keys,x):states[k]=(n,y)
        err=float(total)-target
        if not np.isfinite(err):raise ArithmeticError("nonfinite")
        if save:
            if abs(err)>1e-7:raise ArithmeticError("occupation discontinuity")
            return states
        return err
    err=number(guess)
    if abs(err)>1e-9:
        step=-np.sign(err)*max(.1,abs(err))
        for _ in range(18):
            if err*number(guess+step)<=0:break
            step*=2
        guess=brentq(number,*sorted((guess,guess+step)),xtol=1e-12)
    return guess,number(guess,True)
def finish(r):
    r["gpu_MiB"]=max(samples,default=None)
    return {k:finish_parts(v) for k,v in r.items()}
def finish_parts(v):
    if isinstance(v,(list,tuple)):return [finish_parts(x) for x in v]
    if isinstance(v,dict):return {k:finish_parts(x) for k,x in v.items()}
    return v.tolist() if hasattr(v,"tolist") else v
