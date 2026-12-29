"""Research cases for LISE-Axial. Run with a JSON input and a fresh output path."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from axial import Axial, RHO, HBARC, B, sandwich
from solver import scf, advance
from run import observe, peak_rss_mib, save_state
from moments import form, moments


def require(test, message):
    if not test:
        raise ArithmeticError(message)


def audit(g,s,mu):
    d,t = g.densities(s)
    f,e = g.functional(d,t)
    pairs = [(h,x) for hs,sp in zip(g.matrices(f,mu),s) for h,x in zip(hs,sp)]
    comm=max(np.max(abs(h@x-x@h)) for h,x in pairs)
    idem=max(np.max(abs(x@x-x)) for _,x in pairs)
    np.testing.assert_allclose(d[:,RHO]@g.w,g.numbers,atol=1e-7,rtol=0)
    require(comm<1e-6 and idem<1e-9,'bad static solution')
    return dict(commutator=comm,projector=idem,**observe(g,s))


class Constrained(Axial):
    strength=0.
    def functional(self,d,t):
        f,e=super().functional(d,t)
        if self.strength:
            v=self.strength*form(self,'is2')
            f[:,RHO]+=v
            e['constraint']=v@(self.w*d[:,RHO].real.sum(axis=0))
        return f,e


def pulse(g,c):
    if 'table' in c:
        with np.load(c['table']) as a:
            t,v=a['time'],a['V']
            for name,x in [('r',g.r),('z',g.z)]:
                np.testing.assert_allclose(a[name],x,atol=1e-12,rtol=0)
        require(v.shape==(len(t),2,len(g.r)) and len(t)>=2 and np.all(np.diff(t)>0)
                and t[0]<=0 and t[-1]>=c['dt']*c['steps'] and np.isfinite(v).all()
                and np.isrealobj(v),'invalid external field')
        def interpolate(x):
            i=np.clip(np.searchsorted(t,x),1,len(t)-1)
            return v[i-1]+(v[i]-v[i-1])*((x-t[i-1])/(t[i]-t[i-1]))
        return interpolate
    v=np.array(c['amplitudes'])[:,None]*form(g,c['operator'])
    require(v.shape==(2,len(g.r)) and c['width']>0,'field shape or width')
    return lambda t:v*np.exp(-.5*((t-c['center'])/c['width'])**2)


def propagate(g,s,mu,dt,steps,potential,fragments=None):
    rows=[]
    work=0.
    for i in range(steps+1):
        d,t=g.densities(s)
        f,e=g.functional(d,t)
        rho=d[:,RHO].real
        if fragments is not None:
            weights=g.w*np.where(g.z<0,1.,np.where(g.z>0,0.,.5))
            nleft=rho@weights
            nright=rho@(g.w-weights)
            zleft=(rho.sum(axis=0)@(weights*g.z))/nleft.sum()
            zright=(rho.sum(axis=0)@((g.w-weights)*g.z))/nright.sum()
            fragments.append([i*dt,*nleft,*nright,zleft,zright,zright-zleft])
        v=potential(i*dt)
        if i:
            work+=np.sum((rho+old_rho)*.5*(v-old_v)*g.w)
        old_rho,old_v=rho,v
        total=sum(e.values())+np.sum(v*rho*g.w)
        rows.append([i*dt,*(rho@g.w),total,work,total-work,*moments(g,rho)])
        if i==steps:
            break
        f[:,RHO]+=v
        half=advance(s,g.matrices(f,mu),dt/2)
        mid,_=g.functional(*g.densities(half))
        mid[:,RHO]+=potential((i+.5)*dt)
        s=advance(s,g.matrices(mid,mu),dt)
    rows=np.array(rows)
    require(np.isfinite(rows).all(),'non-finite trajectory')
    return s,rows


def stage1(g,c,out):
    s,mu,log=scf(g)
    base=audit(g,s,mu)
    save_state(out/'seed.npz',g,s,mu)
    q=[]
    for sign in (-1,1):
        g.strength=sign*c['lambda_Q20']
        x,m,_=scf(g)
        q.append(audit(g,x,m))
    g.strength=0.
    require(q[0]['Q20_fm2']>base['Q20_fm2']>q[1]['Q20_fm2'],'constraint response')
    drive=pulse(g,c)
    errors=[]
    for k in (1,2):
        final,rows=propagate(g,s,mu,c['dt']/k,c['steps']*k,drive)
        np.savetxt(out/('drive%d.dat'%k),rows,header='t N Z H W H-W zcm zn zp rn rp beta Q20 Q30 Q40')
        errors.append(np.max(abs(rows[:,5]-rows[0,5])))
        require(np.max(abs(rows[:,1:3]-g.numbers))<1e-7,'particle number drift')
    require(errors[-1]<1e-5,'work balance')
    return dict(base=base,constraints=q,work_errors=errors,iterations=len(log))


def stage2(g,c,out):
    from resident import solve
    from solver import evolve
    device=c['device']
    require(device in ('cpu','cuda'),'device')
    s,mu,x,stats=solve(g,c['steps'],c['dt'],device)
    ref,m,_=scf(g)
    y,_=evolve(g,ref,m,1.e-4,c['steps'],c['dt'],'is2')
    error=max(np.max(abs(a-b)) for p,q in zip(x,y) for a,b in zip(p,q))
    require(error<1.e-6,'independent CPU comparison failed')
    return dict(base=audit(g,s,mu),final=observe(g,x),max_state_error=error,**stats)


def stage3(g,c,out):
    from signed import solve
    require(sum(g.numbers)%2==1,'exactly one odd species required')
    return {mode:solve(g,mode,m=c['m'],blocked=int(g.numbers[1]%2)) for mode in ['efa','exact']}


def half_box_map(nz):
    # Two identical half-box vacua. Polar orthogonalization after spectral projection.
    x,w=np.polynomial.legendre.leggauss(max(64,4*nz))
    u=(x+1)/2
    half=np.sin(np.pi*np.outer(u,np.arange(1,nz+1)))
    overlaps=[np.sqrt(.5)*np.sin(np.pi*np.outer((u+j)/2,np.arange(1,2*nz+1))).T@(w[:,None]*half)
              for j in (0,1)]
    left,sigma,right=np.linalg.svd(np.hstack(overlaps))
    transform=left@right
    require(sigma.min()>1e-5,'singular projection')
    np.testing.assert_allclose(transform.T@transform,np.eye(2*nz),atol=1e-12)
    return transform,float(sigma.min())


def incoming(g,c):
    from solver import rotate
    nz=g.nz
    big=Axial(g.nr,2*nz,g.dr,tuple(2*g.numbers),dz=g.dz,regulator=c['regulator'])
    seed,mu,_=scf(g)
    transform,min_overlap=half_box_map(nz)
    states=[[],[]]
    for i,(small,b) in enumerate(zip(g.blocks,big.blocks)):
        maps=[np.kron(np.eye(small.size//nz),o) for o in np.hsplit(transform,2)]
        for q in (0,1):
            total=np.zeros((2*b.size,2*b.size),complex)
            for side,o in enumerate(maps):
                # Incoming momenta +/- hbar*k, relative pair phase on the right.
                phase=(1-2*side)*c['wave_number']*g.z+side*c['pair_phase'][q]/2
                y=rotate(seed[q][i],small.probe(g.w*phase,density=True),-1.)
                t=np.kron(np.eye(2),o)
                total+=t@y@t.T
            states[q].append(total)
    return big,states,mu,min_overlap


def stage4(g,c,out):
    big,states,mu,min_overlap=incoming(g,c)
    start=observe(big,states)
    save_state(out/'initial.npz',big,states,mu)
    fragments=[]
    final,rows=propagate(big,states,mu,c['dt'],c['steps'],lambda t:np.zeros((2,len(big.r))),fragments)
    np.savetxt(out/'halves.dat',fragments,header='t NL ZL NR ZR zL zR separation')
    save_state(out/'final.npz',big,final,mu)
    np.savetxt(out/'collision.dat',rows,header='t N Z H W H-W zcm zn zp rn rp beta Q20 Q30 Q40')
    idem=max(np.max(abs(x@x-x)) for sp in final for x in sp)
    drift=np.max(abs(rows[:,1:4]-rows[0,1:4]),axis=0)
    np.testing.assert_allclose(rows[0,1:3],big.numbers,atol=1e-7,rtol=0)
    require(idem<1e-9 and max(drift)<1e-5,'collision invariants')
    return dict(initial=start,final=observe(big,final),projector=idem,
                centers_initial=fragments[0][-1],centers_final=fragments[-1][-1],
                min_overlap=min_overlap,drift=drift.tolist(),separation_fm=g.length,
                nominal_Ecm=2*sum(g.numbers)*B*c['wave_number']**2)


def stage5(g,c,out):
    from signed import solve
    x=solve(g,'even')
    s,mu,_=scf(g)
    np.testing.assert_allclose(x['energy_MeV'],audit(g,s,mu)['energy_MeV'],atol=1e-6,rtol=0)
    results={'even':x}
    for label,omega,w,source in [('forward',c['hbar_omega'],0,0),('reverse',-c['hbar_omega'],0,0),
                                 ('free',0,1,0),('pinned',0,1,c['source']),('anti',0,-1,c['source'])]:
        results[label]=solve(g,'thermal',omega=omega,winding=w,temperature=c['temperature'],source=source)
        print(label,results[label],flush=True)
    for a,b in [('forward','reverse'),('pinned','anti')]:
        np.testing.assert_allclose(results[a]['energy_MeV'],results[b]['energy_MeV'],atol=1e-6,rtol=0)
        np.testing.assert_allclose(results[a]['Jz'],-results[b]['Jz'],atol=1e-6)
    require(results['pinned']['gap_n_max']>1.e-4,'missing winding response')
    return results


def stage6(g,c,out):
    from azimuth import run
    require(g.nr<=4 and g.nz<=10,'dense angular reference restricted to small benchmarks')
    return run(g,c)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('card',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    c=json.loads(args.card.read_text(encoding='utf-8-sig'))
    require(c['stage'] in range(1,7) and all(type(c[k]) is int and c[k]>0 for k in ('nr','nz','N','Z')),'invalid grid or nucleus')
    if c['stage']!=3:
        require(not (c['N']%2 or c['Z']%2),'even-even only')
    if c['stage'] in (1,2,4):
        require(c['steps']>0 and c['dt']>0,'positive steps and dt required')
    args.out.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    g=Constrained(c['nr'],c['nz'],c['dr'],(c['N'],c['Z']),dz=c['dz'],regulator=c['regulator'])
    function=globals()['stage%d'%c['stage']]
    result=function(g,c,args.out)
    report=dict(input=c,seconds=perf_counter()-start,rss_MiB=peak_rss_mib(),result=result)
    (args.out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(args.card,report['seconds'],'PASS')


if __name__=='__main__':
    main()
