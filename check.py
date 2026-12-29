from pathlib import Path
import os,sys,subprocess
root=Path(__file__).resolve().parent
env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",CUDA_VISIBLE_DEVICES="-1")
for path in sorted((root/"tests").glob("*.py")):
    subprocess.run([sys.executable,"-B",str(path)],cwd=root,env=env,check=True)
