import sys,time,json
from pathlib import Path
from axial import Axial
from signed import solve
from run import peak_rss_mib
ion,n,device=sys.argv[1:]
n=int(n)
t=time.perf_counter()
c=json.loads(Path(f"LISE-TESTS/survey/{ion}-L18.json").read_text())
g=Axial(n,2*n,9/n,(c["N"],c["Z"]),dz=9/n,regulator="legacy")
if device=="gpu":
    from batch18 import enable
    enable(g)
r=solve(g,"exact",config={0:0,1:0} if ion=="F18" else {},limit=180)
if device=="gpu":
    from batch18 import finish
    r=finish(r)
r.update(seconds=time.perf_counter()-t,rss=peak_rss_mib(),grid=[n,9/n,2*n,9/n])
Path(f"runs/grid18/{ion}-{n}-{device}.json").write_text(json.dumps(r,indent=2,allow_nan=False))
print(r["energy_MeV"],flush=True)
