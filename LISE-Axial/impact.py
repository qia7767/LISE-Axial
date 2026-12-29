"""Head-on TDHFB. Stream diagnostics, save restart states and compare time integrators."""
import argparse
import json
import hashlib
from pathlib import Path
from copy import copy
from time import perf_counter
import numpy as np
from axial import Axial,RHO,PAIR,HBARC,multiply
from run import save_state,peak_rss_mib
from solver import advance


def read(folder):
    c=json.loads((folder/'seed.json').read_text())['card']
    g=Axial(c['nr'],2*c['nz'],c['dr'],(2*c['N'],2*c['Z']),dz=c['dz'],regulator=c['regulator'])
    return c,g


def load(g,path):
    with np.load(path) as z:
        for key in ('r','z','w','numbers'):
            np.testing.assert_allclose(z[key],getattr(g,key),rtol=0,atol=1e-11)
        return [[z['q%d_m%d'%(q,b.m)] for b in g.blocks] for q in (0,1)],z['mu']


def reflect(g,s):
    # For identical ions with equal pairing gauges, z reflection splits
    # up/down spinors into opposite sine parities. Fold quadrature at z=0.
    a=copy(g)
    r,n=g.shape
    ids=np.arange(r*n).reshape(r,n)
    j=ids[:,n//2:].ravel()
    k=ids[:,n//2::-1].ravel()
    a.r,a.z=g.r[j],g.z[j]
    a.w=g.w[j]*np.where(j==k,1.,2.)
    a.coul=.5*(g.coul[np.ix_(j,j)]+g.coul[np.ix_(j,k)])
    a.shape=(r,n//2+1)
    a.blocks=[]
    index=[]
    u=[[],[]]
    for i,b in enumerate(g.blocks):
        for parity in (0,1):
            h=copy(b)
            m=np.arange(b.size)
            take=m[(m%2 ^ (m>=b.split))==parity]
            ind=np.r_[take,take+b.size]
            index.append((i,ind))
            h.t=b.t[take]
            h.size=len(take)
            h.split=b.split//2
            h.comp=[]
            for spin,(_,v,vr,vz,az) in enumerate(b.comp):
                sl=slice(0,h.split) if spin==0 else slice(h.split,None)
                def select(x):
                    return np.ascontiguousarray(x[j,(parity^spin)::2])
                h.comp.append((sl,select(v),select(vr),select(vz),az[j]))
                if spin==0:h.minus=select(b.minus)
                else:h.plus=select(b.plus)
            a.blocks.append(h)
            for q in (0,1):
                other=np.setdiff1d(np.arange(2*b.size),ind)
                if np.max(abs(s[q][i][np.ix_(ind,other)]))>1e-10:
                    raise ValueError('initial state breaks reflection symmetry, use --full')
                u[q].append(s[q][i][np.ix_(ind,ind)])
    def restore(state):
        result=[[np.zeros_like(x) for x in sp] for sp in s]
        for seq,(i,ind) in enumerate(index):
            for q in (0,1):
                result[q][i][np.ix_(ind,ind)]=state[q][seq]
        return result
    return a,u,restore


def rhs(g,s,mu):
    h=g.matrices(g.functional(*g.densities(s),energy=False)[0],mu)
    def comm(a,x):
        y=multiply(a,x)
        return (-1j/HBARC)*(y-y.conj().T)
    return [[comm(a,x) for a,x in zip(hs,sp)] for hs,sp in zip(h,s)]


def shift(s,k,factor):
    return [[x+factor*y for x,y in zip(sp,kp)] for sp,kp in zip(s,k)]


def step(g,s,mu,dt,method):
    if method=='midpoint':
        f,_=g.functional(*g.densities(s))
        half=advance(s,g.matrices(f,mu),dt/2)
        mid,_=g.functional(*g.densities(half))
        return advance(s,g.matrices(mid,mu),dt)
    a=rhs(g,s,mu)
    b=rhs(g,shift(s,a,dt/2),mu)
    d=rhs(g,shift(s,b,dt/2),mu)
    e=rhs(g,shift(s,d,dt),mu)
    return [[x+(dt/6)*(k+2*l+2*m+n) for x,k,l,m,n in zip(*sp)] for sp in zip(s,a,b,d,e)]


def diagnostic(g,s,t,folded,to_host):
    d,kin=g.densities(s)
    _,e=g.functional(d,kin)
    rho=to_host(d[:,RHO].real)
    nu=to_host(d[:,PAIR])
    w,z,r=map(to_host,(g.w,g.z,g.r))
    mass=rho.sum(axis=0)
    numbers=rho@w
    wr=w*np.where(z>0,1.,np.where(z<0,0.,.5))
    right=rho@wr
    if folded:
        right=numbers/2
        wr=w/2
    left=numbers-right
    zr=mass@(wr*z)/right.sum()
    zl=-zr if folded else mass@((w-wr)*z)/left.sum()
    mid=np.abs(z)<1.e-9
    neck=mass[mid][np.argmin(r[mid])]
    core=mass[(r<1.) & mid].max()
    edge=mass@(w*((abs(z)>g.length/2-1.0)|(r>g.radius-1.0)))
    q20=mass@(w*(2*z*z-r*r))
    gap=abs((rho*nu)@w)*g.g/numbers
    return [t,*numbers,float(sum(e.values())),*left,*right,zl,zr,zr-zl,neck,core,edge,q20,*gap]


HEADER='t N Z E NL ZL NR ZR zL zR separation neck core edge Q20 gap_n gap_p'


def main():
    launch=perf_counter()
    p=argparse.ArgumentParser()
    p.add_argument('seed',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--dt',type=float)
    p.add_argument('--steps',type=int)
    p.add_argument('--stride',type=int,default=10)
    p.add_argument('--checkpoint',type=int,default=100)
    p.add_argument('--method',choices=('midpoint','rk4','eager','graph'),default='rk4')
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--full',action='store_true')
    p.add_argument('--restart',type=Path)
    args=p.parse_args()
    if args.method in ('graph','eager') and args.device!='cuda':
        p.error('graph/eager require --device cuda')
    c,host=read(args.seed)
    dt=c['dt'] if args.dt is None else args.dt
    steps=c['steps'] if args.steps is None else args.steps
    if not np.isfinite(dt) or min(dt,steps,args.stride,args.checkpoint)<=0:raise ValueError('invalid steps')
    original=args.seed/'seed.npz'
    digest=hashlib.sha256(original.read_bytes()).hexdigest()
    start=0
    path=original
    if args.restart:
        path=args.restart
        with np.load(path) as z:
            if str(z['digest'])!=digest or float(z['dt'])!=dt or str(z['method'])!=args.method:
                raise ValueError('incompatible checkpoint')
            start=int(z['step'])
    s,mu=load(host,path)
    if not args.full:
        g,s,unfold=reflect(host,s)
    else:
        g,unfold=host,lambda x:x
    to_host=np.asarray
    setup=perf_counter()
    if args.device=='cuda':
        from impact_gpu import cuda
        g,s,to_host,iterate=cuda(g,s,mu,dt,args.method)
    else:
        def iterate(x):return step(g,x,mu,dt,args.method)
    setup_s=perf_counter()-setup
    out=args.out
    out.mkdir(parents=True)
    def download():
        return unfold([[to_host(x) for x in sp] for sp in s])
    def write_checkpoint(i):
        arrays={'q%d_m%d'%(q,b.m):x for q,sp in enumerate(download()) for b,x in zip(host.blocks,sp)}
        tmp=out/'pending.npz'
        np.savez(tmp,**arrays,r=host.r,z=host.z,w=host.w,numbers=host.numbers,mu=mu,
                 step=i,dt=dt,digest=digest,method=args.method)
        tmp.replace(out/'checkpoint.npz')
    rows=[]
    begin=perf_counter()
    advance_s=0.
    check_s=0.
    with (out/'trace.dat').open('w',buffering=1) as stream:
        print('# '+HEADER,file=stream)
        for i in range(start,start+steps+1):
            if i==start or i%args.stride==0 or i%args.checkpoint==0 or i==start+steps:
                row=diagnostic(g,s,i*dt,not args.full,to_host)
                rows.append(row)
                print(*row,file=stream)
                if not np.isfinite(row).all() or max(abs(row[1:3]-host.numbers))>1e-4:
                    raise ArithmeticError('non-finite trajectory or particle drift')
                if abs(row[3]-rows[0][3])>.2:raise ArithmeticError('energy drift above 0.2 MeV')
                if i%args.checkpoint==0 or i==start+steps:
                    print(i,i*dt,row[3],row[10],row[11],perf_counter()-begin,flush=True)
                    save_start=perf_counter()
                    if i>start:write_checkpoint(i)
                    np.savez(out/('density%d.npz'%i),r=to_host(g.r),z=to_host(g.z),
                             rho=to_host(g.densities(s)[0][:,RHO].real),shape=g.shape)
                    check_s+=perf_counter()-save_start
            if i<start+steps:
                tic=perf_counter()
                s=iterate(s)
                advance_s+=perf_counter()-tic
    seconds=perf_counter()-begin
    final=download()
    idem=max(np.max(abs(x@x-x)) for sp in final for x in sp)
    herm=max(np.max(abs(x-x.conj().T)) for sp in final for x in sp)
    if not np.isfinite([idem,herm]).all() or herm>1e-9 or idem>1e-4:
        raise ArithmeticError('projector check failed %g %g'%(idem,herm))
    drift=np.max(abs(np.array(rows)[:,1:4]-rows[0][1:4]),axis=0)
    record=dict(card=c,seed_sha256=digest,device=args.device,folded=not args.full,method=args.method,
                start=start,steps=steps,dt=dt,stride=args.stride,seconds=seconds,s_per_step=seconds/steps,
                drift=drift.tolist(),projector=idem,hermiticity=herm,rss_MiB=peak_rss_mib(),
                setup_s=setup_s,advance_s=advance_s,save_s=check_s,total_s=perf_counter()-launch)
    (out/'summary.json').write_text(json.dumps(record,indent=2,allow_nan=False))
    print(record,flush=True)


if __name__=='__main__':main()
