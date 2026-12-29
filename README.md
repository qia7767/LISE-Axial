# LISE-Axial

**[Download v0.1.0 ZIP](https://github.com/qia7767/LISE-Axial/releases/download/v0.1.0/LISE-Axial-0.1.0.zip)** · [SHA-256](https://github.com/qia7767/LISE-Axial/releases/download/v0.1.0/LISE-Axial-0.1.0.zip.sha256) · [Release notes](https://github.com/qia7767/LISE-Axial/releases/tag/v0.1.0) · [简体中文](README.zh-CN.md)

LISE-Axial is a Python solver for axially symmetric nuclear Hartree–Fock–Bogoliubov (HFB) calculations in cylindrical coordinates. Start with the ²⁰O example to compute a static state and follow its response to a neutron pairing kick. The CPU examples use NumPy and SciPy and require no GPU or C/CUDA build.

The ZIP includes the solver, input cards, tests and selected reference data. Extract it and open a terminal in the directory containing `check.py`. Git users can clone the same version with `git clone --branch v0.1.0 https://github.com/qia7767/LISE-Axial.git`.

## Install and check

Linux CPU with double precision is the primary target. Use Python 3 in an isolated environment. The following commands run all 31 CPU tests. Each group should finish with `OK`.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python check.py
```

## Run the examples

### 1. Oxygen-20 pairing response

```bash
python LISE-Axial/run.py --input LISE-TESTS/O20/Axial/gpv.in --out runs/o20
```

The [quick input](LISE-TESTS/O20/Axial/gpv.in) uses a 4 × 8 grid with 1.25 fm spacing, a 5 fm radius and a 10 fm axial length. It runs eight steps each for positive, negative and zero kicks. Choose a fresh output directory for every run and start a separate process for each input card.

| File in `runs/o20/` | What to check |
|---|---|
| `summary.json` | Grid, backend, iterations, final residual and energy |
| `scf.csv` | Energy, particle numbers and field residual at each self-consistency iteration |
| `density.csv` and `static.npz` | Spatial densities and saved static state |
| `plus.dat`, `minus.dat`, `zero.dat` | Time, particle numbers, pairing observables, FX, FY and energy |

On the release CPU check, the static solver took 33 iterations and reached a field residual of about 6.37 × 10⁻⁸. Results can vary with the numerical libraries. This small case checks the workflow. A physical spectrum requires longer evolution and convergence studies.

### 2. Fluorine-18 configuration survey

```bash
mkdir -p runs
python LISE-Axial/survey.py LISE-TESTS/survey/F18-multi.json runs/F18.json
```

Inspect `trials`, `best`, `efa` and `scan` in `runs/F18.json`. The [input card](LISE-TESTS/survey/F18-multi.json) restricts the search to selected blocked configurations. Check individual errors before comparing energies. The best converged candidate can only be ranked within this set.

## Further calculations

| Task | Starting point |
|---|---|
| Finer static grid | [²⁰O static card](LISE-TESTS/O20/Axial/static.in) and [run.py](LISE-Axial/run.py) |
| Blocking, equal filling and deformation scans | [survey.py](LISE-Axial/survey.py) and [survey cards](LISE-TESTS/survey) |
| Head-on collisions and fragment candidates | [impact.py](LISE-Axial/impact.py), [fragments.py](LISE-Axial/fragments.py) and [examples](LISE-TESTS/impact) |

The radial wall is fixed. Periodic boundaries apply only along the symmetry axis. The default regulator is `legacy`. Check box size, grid spacing, regularization and time step for each system.

**Research limits.** CUDA requires compatible CuPy, NVIDIA drivers and CUDA libraries. GPU batching and off-axis dynamics remain experimental. The two-center basis failed the angular momentum (Jy) conservation check. Fragment identification depends on thresholds and boundaries. See [validation limits](RELEASE.md) before interpreting results.

## Origin and support

Derived from [LISE-hpc at 26992f0](https://github.com/qia7767/LISE-hpc/commit/26992f0a5a8875198e8e07f2272ad6f0324d2be3) and [LANL/LISE](https://github.com/lanl/LISE/tree/89dfb2ab8456179ad6b97fb6669571799b2bd4f4). The [3D C/CUDA solver](https://github.com/qia7767/LISE-hpc) is distributed separately. See [LICENSE](LICENSE) for BSD-3-Clause terms and notices. No upstream endorsement is implied.

[Report an issue](https://github.com/qia7767/LISE-Axial/issues) with your input card, software versions, hardware and convergence log. Remove hostnames and private paths before sharing.
