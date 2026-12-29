"""CUDA resident propagation. Capture a self-contained RK4 step in a private allocator."""
from copy import copy
import cupy as cp
import cupyx


def cuda(host,seed,mu,dt,method):
    from impact import step
    cupyx.seterr(linalg='raise')
    g=copy(host)
    for key in ('r','z','w','coul','probe'):
        setattr(g,key,cp.asarray(getattr(host,key)))
    g.blocks=[]
    for block in host.blocks:
        b=copy(block)
        b.comp=[(s,*(cp.asarray(a) for a in arrays)) for s,*arrays in block.comp]
        b.t,b.plus,b.minus=map(cp.asarray,(b.t,b.plus,b.minus))
        g.blocks.append(b)
    states=[[cp.asarray(x) for x in sp] for sp in seed]
    def eager(x):
        return step(g,x,mu,dt,'rk4' if method=='eager' else method)
    if method not in ('rk4','graph'):
        def timed(x):
            result=eager(x)
            cp.cuda.get_current_stream().synchronize()
            return result
        return g,states,cp.asnumpy,timed
    # Only captured kernels use the private scratch addresses. Keep the pool
    # alive until the final launch completes. Input/output addresses are fixed.
    pool=cp.cuda.MemoryPool()
    stream=cp.cuda.Stream(non_blocking=True)
    cp.cuda.get_current_stream().synchronize()
    from graph_blas import GraphBLAS,active
    from impact_batch import build
    batched=build(g,states,mu,dt) if method=='rk4' else None
    cp.cuda.get_current_stream().synchronize()
    handle=GraphBLAS(stream)
    with stream,cp.cuda.using_allocator(pool.malloc):
        def calculate():
            token=active.set(handle)
            try:
                if batched is not None:return batched()
                nxt=eager(states)
            finally:active.reset(token)
            for sp,ns in zip(states,nxt):
                for x,y in zip(sp,ns):
                    cp.copyto(x,y)
        calculate()
        stream.synchronize()
        for sp,saved in zip(states,seed):
            for x,y in zip(sp,saved):
                x.set(y)
        stream.synchronize()
        stream.begin_capture()
        calculate()
        graph=stream.end_capture()
    stream.synchronize()
    # Graph nodes retain device addresses only. Keep all grouped basis arrays alive.
    def iterate(x,keepalive=batched):
        if x is not states or not pool.total_bytes() or not handle.handle:raise RuntimeError('graph state changed')
        graph.launch(stream)
        stream.synchronize()
        return states
    return g,states,cp.asnumpy,iterate
