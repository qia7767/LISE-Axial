"""Unconstrained angular benchmark with nested spherical momentum spaces."""
import sys,json,time,hashlib,os
from pathlib import Path
from copy import copy
import numpy as np
from offaxis import AngularTD,prepare
from axial import Axial,HBARC
from run import peak_rss_mib

def device(lab,cp):
    a=copy(lab)
    a.grid=copy(lab.grid)
    a.grid.w=cp.asarray(lab.grid.w)
    for key in ('f','w','t','adj','rev','sign','kernel','jy'):
        setattr(a,key,cp.asarray(getattr(lab,key)))
    for key in ('grad','dg'):setattr(a,key,[cp.asarray(v) for v in getattr(lab,key)])
    return a

def run(c,out,dev):
    start=time.perf_counter()
    if c.get('constrain_jy',False):raise ValueError('unconstrained only')
    static=None
    if c['space']=='selfconsistent':
        from spherical import incoming_joint
        lab,x,mu,static=incoming_joint(c)
    else:
        src,x,mu,_=prepare(c)
        x,_=src.displace(x,c['b_fm'])
        nr,k,m=c['basis_nr'],c['kmax'],c['mmax']
        if nr not in (2,3,4) or not 0<k<=np.pi*nr/5 or m<2 or c['steps']<1 or c['dt']<=0:raise ValueError(c)
        if (src.grid.radius,src.grid.length)!=(5.,30.):raise ValueError('reference geometry')
        if c['space']=='box':
            lab=src
        elif c['space']=='joint':
            g=Axial(nr,6*nr,5/nr,src.grid.numbers,regulator='legacy')
            g.g=src.grid.g
            lab=AngularTD(g,c['angular_samples'],cutoff=(k,m))
            ids={mode:i for i,mode in enumerate(lab.modes)}
            if not set(src.modes)<=ids.keys():raise ValueError('cut removes occupied input modes')
            idx=np.concatenate([[ids[v]+i*lab.n for v in src.modes] for i in range(4)])
            y=np.zeros((2,4*lab.n,4*lab.n),complex)
            y[:,2*lab.n:,2*lab.n:]=np.eye(2*lab.n)
            y[:,idx[:,None],idx]=x
            x=y
        else:raise ValueError('space')
    digest=hashlib.sha256(x.tobytes()).hexdigest()
    initial=lab.record(x,0)[0]
    prep=time.perf_counter()-start
    mem=0.
    if dev=='cuda':
        import cupy as cp
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
        from space_gpu import nvml
        usage=nvml()
        work=device(lab,cp)
        state=cp.asarray(x)
        def sync():cp.cuda.get_current_stream().synchronize()
        sync()
    else:
        if dev!='cpu':raise ValueError(dev)
        work,state=lab,x
        def sync():pass
    n=2*lab.n
    def jy():
        return sum((work.jy.conj()*u[:n,:n]).sum().real.item() for u in state)
    series=[jy()]
    elapsed=0.
    for i in range(c['steps']):
        t=time.perf_counter()
        state=work.step(state,mu,c['dt'])
        sync()
        elapsed+=time.perf_counter()-t
        series.append(jy())
        if dev=='cuda':mem=max(mem,usage(os.getpid()))
    final=state if dev=='cpu' else cp.asnumpy(state)
    last=lab.record(final,c['dt']*c['steps'])[0]
    err=float(abs(final@final-final).max())
    if err>1.e-4 or abs(last[3]-initial[3])>.01 or (dev=='cuda' and not mem):raise ArithmeticError(err)
    np.testing.assert_allclose([initial[1:3],last[1:3]],[lab.grid.numbers]*2,rtol=0,atol=1e-7)
    report=dict(static=static,card=c,device=dev,seed=digest,n=lab.n,max_m=int(max(lab.l)),nphi=lab.count,
        Jy=series,drift=max(abs(np.array(series)-series[0])),initial=initial.tolist(),last=last.tolist(),
        projector=err,prepare_s=prep,advance_s=elapsed,total_s=time.perf_counter()-start,
        rss_MiB=peak_rss_mib(),gpu_MiB=mem)
    out.mkdir(parents=True)
    np.save(out/'state.npy',final)
    (out/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(out,report['drift'],elapsed,mem,flush=True)

if __name__=='__main__':run(json.loads(Path(sys.argv[1]).read_text()),Path(sys.argv[2]),sys.argv[3])
