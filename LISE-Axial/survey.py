"""Axial odd-odd blocking, signed-Ω search and linear quadrupole scans."""
import sys,json,time,itertools
from pathlib import Path
from axial import Axial
from signed import solve
from run import peak_rss_mib

def run(c):
    start=time.perf_counter()
    g=Axial(c['nr'],c['nz'],c['dr'],(c['N'],c['Z']),dz=c['dz'],regulator=c['regulator'])
    if c.get("resident"):
        import batch18
        batch18.enable(g)
    odd=[i for i,n in enumerate(g.numbers) if n%2]
    choices=[list(itertools.product(c['blocks'][str(i)],range(c.get('branches',1)))) for i in odd]
    options=dict(cuda=c.get('cuda',False),tol=c.get('cluster_MeV',0.))
    trials=[]
    for values in itertools.product(*choices):
        config={i:v[0] for i,v in zip(odd,values)}
        options["ranks"]={i:v[1] for i,v in zip(odd,values)}
        try:
            sol=solve(g,'exact',config=config,limit=180,**options)
            trials.append(dict(config=config,ranks=options["ranks"],result=sol))
        except (ValueError,ArithmeticError,RuntimeError) as err:
            trials.append(dict(config=config,ranks=options["ranks"],error=str(err)))
    complete=[t for t in trials if 'result' in t]
    if not complete:raise ArithmeticError(str(trials))
    floor=min(t['result']['energy_MeV'] for t in complete)
    best=next(t for t in complete if t['result']['energy_MeV']<=floor+1e-9)
    cfg=best['config']
    options['ranks']=best['ranks']
    try:efa=solve(g,'efa',config=cfg,limit=180,**options) if odd else None
    except (ValueError,ArithmeticError,RuntimeError) as err:efa=dict(error=str(err))
    scan=[]
    for sign in (1,-1):
        track={}
        for step in [0]+c['lambda_abs']:
            lam=sign*step
            try:
                sol=solve(g,'exact',config=cfg,lam=lam,tracking=track,limit=180,**options)
            except (ValueError,ArithmeticError,RuntimeError) as err:
                scan.append(dict(lam=lam,error=str(err)))
                break
            if sign==1 or step:scan.append(dict(lam=lam,**sol))
    targets=[]
    if c.get('targets'):
        from scipy.optimize import brentq
        if odd:raise ValueError('fixed Q20 currently requires an even pair')
        cache={v['lam']:v for v in scan if 'Q20' in v}
        for target in c['targets']:
            def diff(lam):
                if lam not in cache:
                    cache[lam]=dict(lam=lam,**solve(g,'exact',config={},lam=lam,limit=180,**options))
                return cache[lam]['Q20']-target
            lam=brentq(diff,min(cache),max(cache),xtol=1.e-9)
            if abs(diff(lam))>1e-5:raise ArithmeticError('Q20 discontinuity')
            targets.append(dict(target=target,**cache[lam]))
    report=dict(card=c,targets=targets,seconds=time.perf_counter()-start,rss=peak_rss_mib(),
                trials=trials,best=cfg,best_ranks=best["ranks"],efa=efa,scan=scan)
    return batch18.finish(report) if c.get('resident') else report
if __name__=='__main__':
    c=json.loads(Path(sys.argv[1]).read_text())
    if len(sys.argv)>3 and sys.argv[3]=="resident":c["resident"]=True
    result=run(c)
    Path(sys.argv[2]).write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result['best'],[t.get('error') for t in result['trials']],[t.get('error') for t in result['scan']])
