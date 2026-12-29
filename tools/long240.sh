set -eu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HO_LENGTH=2.0 DUAL_DT=0.2 DUAL_METHOD=unitary SEPARATION=7
mkdir -p runs/long240
for A in 16 20; do
 python3 -B LISE-Axial/dual.py "$A" 10 32 gpu 1200 runs/long240/$A.json >runs/long240/$A.log 2>&1
done
for mode in streams merged; do
 arg=""
 if [ "$mode" = merged ]; then arg=merge; fi
 python3 -B LISE-Axial/batch_curve.py gpu bench $arg >runs/long240/$mode.log 2>&1
done
