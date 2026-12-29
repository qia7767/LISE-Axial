"""Resident CUDA arrays for HFB and midpoint TDHFB. CPU builds the basis once."""
from copy import copy
import numpy as np
from solver import fill, initial, kick, advance
from axial import RHO
from time import perf_counter


def solve(host,steps,dt,device):
    xp=np
    if device=='cuda':
        import cupy as xp
        import cupyx
        cupyx.seterr(linalg='raise')
    start=perf_counter()
    g=copy(host)
    for key in ('r','z','w','coul','probe'):
        setattr(g,key,xp.asarray(getattr(g,key)))
    g.blocks=[]
    for block in host.blocks:
        b=copy(block)
        b.comp=[(s,*(xp.asarray(a) for a in arrays)) for s,*arrays in block.comp]
        b.t,b.plus,b.minus=map(xp.asarray,(b.t,b.plus,b.minus))
        g.blocks.append(b)
    mu=[-12.5,-12.5]
    f=xp.asarray(initial(host))
    history=[]
    for iteration in range(1,101):
        states=[]
        for q,hs in enumerate(g.matrices(f,[0.,0.])):
            mu[q],sp=fill(hs,g.numbers[q],mu[q],xp=xp)
            states.append(sp)
        new,parts=g.functional(*g.densities(states))
        err=new-f
        if float(xp.max(abs(err)))<1.e-7:
            break
        history=(history+[(f+.25*err,err.ravel())])[-9:]
        a=xp.stack([r for _,r in history])
        mat=a@a.T
        mat+=xp.eye(len(mat))*xp.trace(mat)*1.e-13
        weights=xp.linalg.solve(mat,xp.ones(len(mat)))
        f=sum(v*w for (v,_),w in zip(history,weights/weights.sum()))
    else:
        raise ArithmeticError('SCF iteration limit')
    def download(s):
        if xp is np:return s
        return [[xp.asnumpy(x) for x in sp] for sp in s]
    seed=download(states)
    static=perf_counter()-start
    s=kick(g,states,1.e-4,'is2')
    for _ in range(steps):
        f,_=g.functional(*g.densities(s))
        mid=advance(s,g.matrices(f,mu),dt/2)
        f,_=g.functional(*g.densities(mid))
        s=advance(s,g.matrices(f,mu),dt)
    final=download(s)
    return seed,mu,final,dict(iterations=iteration,static_s=static,td_s=perf_counter()-start-static,
        device=device,pool_MiB=xp.get_default_memory_pool().total_bytes()/2**20 if xp is not np else None)
