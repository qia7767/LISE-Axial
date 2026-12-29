"""Shared immutable device basis, independent CUDA streams per constraint."""
import sys,json,time,contextlib,threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from axial import Axial
from signed import solve
from run import peak_rss_mib
t=time.perf_counter()
dev=sys.argv[1]
gpu=dev=="gpu"
if dev not in ("cpu","gpu"):raise ValueError(dev)
small="smoke" in sys.argv
bench="bench" in sys.argv
if small and bench:raise ValueError("choose smoke or bench")
out=Path("runs/curve-smoke" if small else "runs/dual")
if bench:out=Path("runs/long240")/("merged" if "merge" in sys.argv else "streams")
out.mkdir(parents=True,exist_ok=True)
c=json.loads(Path("LISE-TESTS/survey/F18-batch.json").read_text())
if small:c.update(nr=3,nz=6,dr=1.5,dz=1.5)
worker=threading.local()
g=Axial(c["nr"],c["nz"],c["dr"],(9,9),dz=c["dz"])
if gpu:
    import batch18 as b,cupy as cp
    b.enable(g)
    cp.cuda.Device().synchronize()
    if "merge" in sys.argv:
        from merge_eigh import Merge
        b.small_eigh=Merge(cp)
def stream():
    if not gpu:return contextlib.nullcontext()
    if not hasattr(worker,"stream"):worker.stream=cp.cuda.Stream(non_blocking=True)
    return worker.stream
def one(item):
    i,j=item
    p=out/f"{dev}-{i}-{j}.json"
    if p.exists():return
    start=time.perf_counter()
    try:
        with stream():
            r=solve(g,"exact",config=dict(enumerate(c["blocks"][i])),lam=c["lambda"][j],limit=180,tracking={})
            if gpu:r=b.finish(r)
            r.update(index=i,lam=c["lambda"][j],seconds=time.perf_counter()-start,elapsed=time.perf_counter()-t,rss=peak_rss_mib())
            p.write_text(json.dumps(r,allow_nan=False))
            print(i,j,r["energy_MeV"],r["elapsed"],flush=True)
    except Exception:
        raise
jobs=[(i,j) for j in range(5) for i in range(len(c["blocks"]))]
if small or bench:jobs=jobs[:4]
elif not gpu:jobs=jobs[:3]
elif "extra" in sys.argv:jobs=c["extra"]
else:jobs+=c["extra"]
with ThreadPoolExecutor(max_workers=2 if gpu else 3) as pool:list(pool.map(one,jobs))

if gpu:print("merged calls",getattr(b.small_eigh,"count",0))
