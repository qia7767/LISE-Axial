"""Real axial sectors, signed Omega, spin and azimuthal current. Static only."""
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit
from axial import RHO,PAIR,W0,diag,sandwich
from solver import initial


def block(g,k):
    i=k if k>=0 else -1-k
    return g.blocks[i] if i<len(g.blocks) else None


def components(g,k):
    b=block(g,k)
    if b is not None:
        for j,(s,x,r,z,_) in enumerate(b.comp):
            spin=(1-2*j)*(1 if k>=0 else -1)
            ell=k+(spin<0)
            yield spin,s,x,r,z,ell/g.r,(-1 if k<0 and j else 1)


def odd_density(g,k,rho):
    # s_z, s_r, (curl j)_z and (curl j)_r
    a=np.zeros((4,len(g.w)))
    for spin,s,x,r,z,l,_ in components(g,k):
        y=x@rho[s,s]
        a[0]+=spin*diag(y,x)
        a[2]+=2*l*diag(y,r)
        a[3]-=2*l*diag(y,z)
    (i,u,*_),(j,d,*_)=block(g,k).comp
    a[1]=2*(1 if k>=0 else -1)*diag(u@rho[i,j],d)
    return a


def odd_h(g,k,v):
    b=block(g,k)
    h=np.zeros((b.size,b.size))
    for spin,s,x,r,z,l,_ in components(g,k):
        a=sandwich(x,l*v[2],r)-sandwich(x,l*v[3],z)
        h[s,s]=spin*sandwich(x,v[0],x)+a+a.T
    (i,u,*_),(j,d,*_)=b.comp
    h[i,j]=(1 if k>=0 else -1)*sandwich(u,v[1],d)
    h[j,i]=h[i,j].T
    return h


def pairing(g,k,w):
    for spin,i,x,_,_,_,p in components(g,k):
        for other,j,y,_,_,_,q in components(g,k-w):
            if spin==other:
                yield i,j,x,y,p*q


def build(g,field,odd,w,omega):
    f=field*g.w
    f[PAIR]=0
    m=len(g.blocks)
    hs={}
    for k in range(-m,m):
        b=block(g,k)
        h=b.matrix(f)[:b.size,:b.size]
        v=odd_h(g,k,odd*g.w)
        hs[k]=(h+v,h-v)
    result={}
    empty=np.empty((0,0))
    for k in range(-m+min(0,w),m+max(0,w)):
        h=hs[k][0] if k in hs else empty
        t=hs[k-w][1] if k-w in hs else empty
        delta=np.zeros((len(h),len(t)))
        for i,j,x,y,p in pairing(g,k,w):
            delta[i,j]=p*sandwich(x,g.w*field[PAIR],y)
        a=np.vstack((np.hstack((h,delta)),np.hstack((delta.T,-t))))
        a-=np.eye(len(a))*omega*(k+.5-w/2)
        result[k]=(len(h),a)
    return result


def follow(e,u,ref,tol):
    # Score whole near-degenerate eigenspaces, retain an eigenstate for stationarity.
    scores=abs(ref@u)**2
    groups=np.split(np.arange(len(e)),np.flatnonzero(np.diff(e)>tol)+1)
    group=max(groups,key=lambda a:scores[a].sum())
    return int(group[np.argmax(scores[group])]),float(scores[group].sum()),len(group)

def occupy(mats,target,guess,mode,m,temperature,omega,reference=None,selected=None,rank=0,tol=0.,cuda=False):
    states={}
    def number(mu):
        total=0.
        shift=rank
        order=[m]+[k for k in mats if k!=m] if mode in ('exact','efa') else mats
        for k in order:
            n,a=mats[k]
            h=a.copy()
            h.flat[::len(h)+1]+=np.r_[-np.ones(n),np.ones(len(a)-n)]*mu
            if cuda:
                import cupy as cp
                e,u=map(cp.asnumpy,cp.linalg.eigh(cp.asarray(h)))
            else:e,u=np.linalg.eigh(h)
            if temperature:
                f=expit(-e/temperature)
            else:
                f=(np.arange(len(e))<len(e)-n).astype(float)
                if mode in ('exact','efa'):
                    if k==m:
                        if mode in ('exact','efa'):
                            if reference is not None:
                                shift,score,width=follow(e[n:],u[:,n:],reference,tol) if tol else (int(np.argmax(abs(reference@u[:,n:]))),None,1)
                            if not 0<=shift<n:raise ValueError("rank")
                            if selected is not None:selected[:]=[u[:,n+shift].copy(),shift,score if reference is not None else None,width if reference is not None else 1]
                        f[n+shift]=1 if mode=='exact' else .5
                        if mode=='efa': f[n-1-shift]=.5
                    if k==-1-m:
                        f[n-1-shift]=0 if mode=='exact' else .5
                        if mode=='efa': f[n+shift]=.5
            x=(u*f)@u.T
            states[k]=(n,x)
            total+=np.trace(x[:n,:n])
        return total-target
    err=number(guess)
    if abs(err)>1.e-9:
        step=-np.sign(err)*max(.1,abs(err))
        for _ in range(18):
            if err*number(guess+step)<=0:break
            step*=2
        guess=brentq(number,*sorted((guess,guess+step)),xtol=1e-12)
        if abs(number(guess))>1.e-7:raise ArithmeticError('occupation discontinuity')
    return guess,states


def densities(g,states,w):
    d=np.zeros((2,8,len(g.w)))
    odd=np.zeros((4,len(g.w)))
    t=jz=0.
    for q,sp in enumerate(states):
        for k,(n,a) in sp.items():
            if not n:continue
            b=block(g,k)
            y=np.zeros((2*n,2*n))
            rho=a[:n,:n]
            y[:n,:n]=rho*.5
            t+=b.accumulate(y,d[q])
            odd+=odd_density(g,k,rho)
            jz+=(k+.5)*np.trace(rho)
            for i,j,x,z,p in pairing(g,k,w[q]):
                d[q,PAIR]-=.5*p*diag(x@a[:n,n:][i,j],z)
    f,e=g.functional(d,t)
    e['odd_so']=-W0*(g.w@(odd[:2]*odd[2:]).sum(axis=0))
    return np.vstack((f.reshape(16,-1),-W0*odd[[2,3,0,1]])),e,d,jz


def solve(g,mode,m=0,omega=0.,winding=0,temperature=0.,limit=120,source=0.,blocked=0,config=None,lam=0.,tracking=None,ranks=None,tol=0.,cuda=False):
    if mode not in ('even','exact','efa','thermal'):raise ValueError(mode)
    if not 0<=m<len(g.blocks):raise ValueError('invalid Omega')
    if blocked not in (0,1) or (blocked==1 and mode not in ('efa','exact')):
        raise ValueError('invalid blocked species')
    if (omega or winding) and (temperature<=0 or mode!='thermal'):
        raise ValueError('rotation and vortex branch requires positive T')
    if config is None:config={blocked:m}
    elif mode not in ('exact','efa') or set(config)!={q for q in (0,1) if g.numbers[q]%2}:
        raise ValueError('blocked configuration does not match odd species')
    if any(not -len(g.blocks)<=v<len(g.blocks) for v in config.values()):raise ValueError('Omega')
    op=2*g.z**2-g.r**2
    selected=[[],[]]
    refs={} if tracking is None else dict(tracking)
    w=(winding,0)
    f=initial(g)
    if winding:f[0,PAIR]*=np.tanh(g.r/1.5)**abs(winding)
    fields=np.vstack((f.reshape(16,-1),np.zeros((4,len(g.r)))))
    history=[]
    mu=[-10.,-10.]
    for it in range(1,limit+1):
        states=[]
        for q in range(2):
            field=fields[q*8:q*8+8].copy()
            if q==0 and source:
                field[PAIR]+=source*np.tanh(g.r/1.5)**abs(winding)*g.probe
            field[RHO]+=lam*op
            a=build(g,field,fields[16:],w[q],omega)
            channel=mode if q in config else 'even'
            try:
                mu[q],x=occupy(a,g.numbers[q],mu[q],channel,config.get(q,0),temperature,omega,refs.get(q),selected[q],(ranks or {}).get(q,0),tol,cuda)
            except ArithmeticError:
                if channel not in ('exact','efa') or q in refs or not selected[q]:raise
                # Keep this quasiparticle branch fixed while bracketing the chemical potential.
                refs[q]=selected[q][0].copy()
                mu[q],x=occupy(a,g.numbers[q],mu[q],channel,config[q],temperature,omega,refs[q],selected[q],(ranks or {}).get(q,0),tol,cuda)
            states.append(x)
        new,e,d,jz=densities(g,states,w)
        err=new-fields
        norm=abs(err).max()
        if norm<1.e-7:break
        history=(history+[(fields+.25*err,err.ravel())])[-9:]
        r=np.stack([a for _,a in history])
        mat=r@r.T
        mat+=np.eye(len(mat))*np.trace(mat)*1.e-13
        weights=np.linalg.solve(mat,np.ones(len(mat)))
        fields=sum(t*y for t,(y,_) in zip(weights/weights.sum(),history))
    else:raise ArithmeticError('signed SCF residual %g'%norm)
    num=d[:,RHO]@g.w
    comm=0.
    for q,sp in enumerate(states):
        field=new[q*8:q*8+8].copy()
        if q==0 and source:
            field[PAIR]+=source*np.tanh(g.r/1.5)**abs(winding)*g.probe
        field[RHO]+=lam*op
        mats=build(g,field,new[16:],w[q],omega)
        for k,(n,x) in sp.items():
            h=mats[k][1]
            idx=np.arange(len(h))
            h[idx,idx]+=np.where(idx<n,-mu[q],mu[q])
            comm=max(comm,abs(h@x-x@h).max())
    if comm>=1.e-6:raise ArithmeticError('signed commutator')
    np.testing.assert_allclose(num,np.asarray(g.numbers),rtol=0,atol=1e-7)
    purity=sum(np.trace(x-x@x) for sp in states for _,x in sp.values())
    if not temperature:
        np.testing.assert_allclose(np.stack([jz,purity]),np.asarray([sum(v+.5 for v in config.values()) if mode=='exact' else 0,len(config) if mode=='efa' else 0]),atol=1e-7)
    links={}
    if tracking is not None:
        for q in config:
            vec,index,score,width=selected[q]
            links[q]=dict(index=index,subspace_weight=score,width=width,overlap=float(abs(vec@tracking[q])) if q in tracking else None)
            tracking[q]=vec
    return dict(Q20=float((d[:,RHO].sum(axis=0)*op)@g.w),links=links,mode=mode,iterations=it,residual=norm,commutator=comm,NZ=num.tolist(),Jz=jz,
                energy_MeV=sum(e.values()),parts=e,mixing_trace=purity,
                gap_n_max=float(abs(g.g*d[0,PAIR]).max()))
