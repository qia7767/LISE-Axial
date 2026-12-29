"""Run the axial grid series serially on GPU 0 and sample per-PID NVML memory (Linux)."""
import ctypes as ct
import json,os,subprocess,sys,time
from pathlib import Path

class Process(ct.Structure):
    _fields_=[('pid',ct.c_uint),('used',ct.c_ulonglong),('gi',ct.c_uint),('ci',ct.c_uint)]

def nvml():
    lib=ct.CDLL('libnvidia-ml.so.1')
    dev=ct.c_void_p()
    def check(rc):
        if rc: raise RuntimeError('NVML code %d'%rc)
    check(lib.nvmlInit_v2())
    check(lib.nvmlDeviceGetHandleByIndex_v2(0,ct.byref(dev)))
    def usage(pid):
        procs=(Process*128)()
        n=ct.c_uint(len(procs))
        check(lib.nvmlDeviceGetComputeRunningProcesses_v3(dev,ct.byref(n),procs))
        for p in procs[:n.value]:
            if p.pid==pid and p.used!=2**64-1:return p.used/2**20
        return 0.
    return usage

def dump(path,record):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(record,indent=2,allow_nan=False))
    tmp.replace(path)

def run(root,name,usage):
    seed=root/name
    dest=root/(name+'-td')
    record=root/(name+'.gpu.json')
    if dest.exists() or record.exists(): raise FileExistsError(name)
    subprocess.run(['sha256sum','-c',str(root/(name+'.sha256'))],check=True)
    card=json.loads(Path('LISE-TESTS/impact/space',name+'.json').read_text())
    if json.loads((seed/'seed.json').read_text())['card']!=card:raise ValueError(name)
    cmd=[sys.executable,'-B','LISE-Axial/impact.py',str(seed),str(dest),'--device','cuda','--stride','5','--checkpoint','100']
    start=time.monotonic()
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
    with (root/(name+'.td.log')).open('w') as log:
        with subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT) as p:
            info=dict(pid=p.pid,samples=0,gpu_MiB=0.,rss_MiB=0.,exit=None,interval_s=.2)
            while p.poll() is None:
                mem=usage(p.pid)
                info['gpu_MiB']=max(info['gpu_MiB'],mem)
                info['samples']+=int(mem>0)
                try:
                    for line in Path('/proc/%s/status'%p.pid).read_text().splitlines():
                        if line.startswith('VmHWM:'):
                            info['rss_MiB']=max(info['rss_MiB'],int(line.split()[1])/1024)
                except (FileNotFoundError,ProcessLookupError):pass
                info['wall_s']=round(time.monotonic()-start,3)
                if info['samples']%25==1:dump(record,info)
                time.sleep(.2)
            info.update(exit=p.returncode,wall_s=round(time.monotonic()-start,3))
    if p.returncode==0:
        final=json.loads((dest/'summary.json').read_text())
        info['rss_MiB']=max(info['rss_MiB'],final['rss_MiB'])
    dump(record,info)
    print(name,info,flush=True)
    return not p.returncode and info['samples']>0

if __name__=='__main__':
    usage=nvml()
    root=Path(os.getenv('SPACE_DIR','runs/space'))
    ok=True
    for name in sys.argv[1:]:
        print(time.ctime(),name,flush=True)
        ok=run(root,name,usage) and ok
    sys.exit(0 if ok else 1)
