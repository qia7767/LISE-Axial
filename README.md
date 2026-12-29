# LISE-Axial

**English** · [简体中文](README.zh-CN.md)

**[Download preview v0.1.0-alpha.2 ZIP](https://github.com/qia7767/LISE-Axial/releases/download/v0.1.0-alpha.2/LISE-Axial-0.1.0-alpha.2.zip)** · [SHA-256](https://github.com/qia7767/LISE-Axial/releases/download/v0.1.0-alpha.2/LISE-Axial-0.1.0-alpha.2.zip.sha256) · [Release notes](https://github.com/qia7767/LISE-Axial/releases/tag/v0.1.0-alpha.2) · [Stable v0.1.0](https://github.com/qia7767/LISE-Axial/releases/tag/v0.1.0) · Linux / Python / FP64

LISE-Axial solves the static and time-dependent Hartree–Fock–Bogoliubov (HFB and TDHFB) equations for axially symmetric nuclei. It works in cylindrical coordinates r and z and uses rotational symmetry about the z axis to group states by angular momentum projection Ω. Applications include oxygen isotope ground states, small-amplitude response, blocked states and axial deformation.

[Quick start](#quick-start) · [Features and validation](#features-and-validation) · [Input cards](#input-cards) · [GPU runs](#gpu-runs) · [Unitary propagation](#unitary-propagation) · [Known limitations](#known-limitations) · [License](LICENSE)

> Start with the ²⁰O CPU test. Off-axis collisions break axial symmetry, so the experimental collision models add azimuthal modes or a three-dimensional shell basis. Their physical results, timings and memory requirements do not transfer directly to the 2D solver.

## Quick start

Run these commands from the project root. The CPU solver requires only Python 3, NumPy and SciPy. A GPU is optional.

~~~bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy scipy
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p runs
python -B LISE-Axial/run.py --input LISE-TESTS/O20/Axial/gpv.in --out runs/o20-gpv
python -B LISE-Axial/survey.py LISE-TESTS/survey/F18-multi.json runs/f18.json
~~~

1. The [²⁰O quick test](LISE-TESTS/O20/Axial/gpv.in) solves for a self-consistent static state in a small box, then evolves three trajectories with zero, positive and negative pairing kicks. Check `runs/o20-gpv/summary.json` and `scf.csv`. The regression values for this card are approximately −138.147129 MeV for the static energy and 1.44682 MeV for the average neutron pairing gap.
2. The [¹⁸F multibranch survey](LISE-TESTS/survey/F18-multi.json) tries two quasiparticle indices each for neutrons and protons. In `runs/f18.json`, check `trials` for failures and review `best`, `best_ranks`, `efa` and `scan`. The lowest candidate energy for this card is approximately −115.775654 MeV.
3. Run `python check.py` in this standalone distribution. The full development tree also supports `make check-axial PYTHON=python3`. All 31 CPU tests passed on the extracted v0.1.0-alpha.2 package. These tests check the numerical implementation. Assess convergence separately with respect to grid spacing, cutoff and time step.

## Features and validation

🟢 Verified for the listed cases · 🟡 Limited validation · 🟠 Experimental · ⬜ Not implemented

| Feature | Status | Validation scope |
|---|---|---|
| Static HFB in 2D r–z coordinates | 🟢 | Self-consistent iterations, particle numbers and residuals for ¹⁶O and ²⁰O |
| Axial symmetry reduction | 🟢 | For ²⁰O, results agreed with an explicit azimuthal calculation in the same cylindrical spectral space |
| Independent radial and axial grids | 🟢 | Equal and unequal spacings, basis orthogonality and kinetic energy |
| SeaLL1 fields and spin–orbit terms | 🟢 | Numerical checks of kinetic, volume, surface, Coulomb and pairing terms and time-even and time-odd fields |
| Boundaries and regularization | 🟡 | Hard walls, axial periodicity and three pairing schemes compared for ²⁰O |
| Time-dependent small-amplitude response | 🟢 | Positive, negative and zero kicks for giant pairing vibrations (GPV), plus time-step regression tests |
| Axially symmetric external fields | 🟡 | Multipole excitations, Gaussian pulses and tabulated fields with interpolation, all preserving axial symmetry |
| Blocking and equal filling in odd-mass nuclei | 🟢 | Selected Ω values for ¹⁹O, ²¹O, ¹⁷F and ¹⁹F |
| Pure states and equal filling in odd–odd nuclei | 🟢 | Simultaneous neutron and proton blocking in ¹⁸F, with CPU and GPU candidate energies compared |
| Multibranch search and tracking near degeneracies | 🟡 | Selects states by overlap between neighboring points within specified Ω and index ranges. No parallel transport within degenerate subspaces |
| Quadrupole constraints and deformation curves | 🟡 | ¹⁶O, ²⁰O and ¹⁸F. For even–even nuclei, the solver can find the multiplier for a target Q20 |
| Lower energy envelope | 🟡 | Three ¹⁸F candidates compared only over the Q20 range shared by all branches |
| Head-on collisions and restarts | 🟡 | ¹⁶O+¹⁶O and ²⁰O+²⁰O, including relative pairing phase tests |
| Fragment identification | 🟡 | Connectivity, mass stability and threshold sensitivity checks yield fragment candidates |
| GPU-resident static calculations with CUDA | 🟢 | CPU comparisons across six grid configurations for ¹⁶O, ²⁰O and ¹⁸F |
| GPU deformation scans and two concurrent streams | 🟡 | 18 fine-grid points for ¹⁸F, with three unconstrained candidates checked on the CPU |
| Batched eigensolves across configurations | 🟠 | Groups small blocks of equal dimension. Waiting and synchronization affect performance |
| Rotation and vortices | 🟠 | Research prototypes under restricted symmetries |
| Off-axis collisions and exponential propagation | 🟠 | Full-shell and two-center calculations compared. The two-center basis failed the Jy conservation check |
| Triaxial potential energy surfaces, arbitrary nonaxial fields and coordinated multi-GPU runs | ⬜ | Unsupported by the current 2D solver |

## Input cards

The [²⁰O static input](LISE-TESTS/O20/Axial/static.in) defines the grid as follows. Lengths are in fm.

~~~text
nr 12
dr 0.75

nz 24
dz 0.75
~~~

The radius is `nr × dr` and the full axial length is `nz × dz`. For this card, the diameter and axial length are both 18 fm. Grid spacing defines the spectral space. The quadrature rule determines the number of integration points. Units are fm/c for time, MeV for energy and ℏ for angular momentum.

| Parameter | Meaning and constraints |
|---|---|
| `N`, `Z` | Neutron and proton numbers. For blocking in odd nuclei, use a JSON card with `survey.py` |
| `boundary wall` | Wave functions vanish at the outer radial wall and both axial ends. Solutions are regular on the axis |
| `boundary periodic` | Periodic only along z. Requires even `nz`. The radial wall remains hard and the Coulomb calculation assumes an isolated system |
| `regulator legacy` | Default pairing regularization for comparison with historical benchmarks |
| `regulator cylinder` | Cylindrical momentum domain. Required by `run.py` when `dr` and `dz` differ |
| `regulator matched` | Matches the free pairing response. Requires dr=dz and nz=2nr. See the [example](LISE-TESTS/O20/Axial/matched.in) |
| `steps`, `dt` | Use `steps=0` for a static calculation. Recheck the time step after changing the cutoff |
| `blocks`, `branches` | In `survey.py`, 0 denotes neutrons and 1 denotes protons. Integer k corresponds to Ω=k+½. `branches` counts the positive-energy indices tried for each Ω |
| `lambda_abs` | Scans E+λQ20, where Q20=∫(2z²−r²)ρ d³x. Compare configurations at the same Q20. Matching λ alone is insufficient |

Run the fine-grid static example with the following command.

~~~bash
python -B LISE-Axial/run.py --input LISE-TESTS/O20/Axial/static.in --out runs/o20-static
~~~

## GPU runs

Install an NVIDIA driver, CuPy compatible with your CUDA environment and the required runtime libraries. Check that the device is visible before running each calculation in a separate process on one GPU.

~~~bash
python -c "import cupy as cp; print(cp.cuda.runtime.getDeviceCount())"
python -B LISE-Axial/survey.py LISE-TESTS/survey/F18-resident.json runs/f18-gpu.json resident
python -B LISE-Axial/batch_curve.py gpu smoke
~~~

The [GPU-resident survey](LISE-TESTS/survey/F18-resident.json) uses an 18 fm box and 1.5 fm spacing. The `smoke` option runs only four small-grid tasks. Omitting it selects the [fine-grid batch](LISE-TESTS/survey/F18-batch.json), which takes substantially more GPU memory and time. Use a fresh working directory when testing `merge` so existing output cannot cause tasks to be skipped.

### Resource usage

Each row describes one unconstrained static calculation. The GPU was an RTX PRO 4000. CPU runs used one thread on a shared server. Timings include initialization and the self-consistent solve. Periodic sampling of GPU memory per process can miss brief peaks.

| Nucleus | nr dr nz dz | CPU RSS (MiB) | GPU memory (MiB) | GPU time (s) |
|---|---|---:|---:|---:|
| ¹⁶O | 12 0.75 24 0.75 | 1581 | 2306 | 466 |
| ²⁰O | 12 0.75 24 0.75 | 1580 | 2342 | 577 |
| ¹⁸F | 12 0.75 24 0.75 | 1580 | 2630 | 595 |

**Check available GPU memory before launching a full scan.** An earlier two-stream ¹⁸F fine-grid batch reached a sampled peak of about 22.2 GiB per process, including cached memory pool allocations. Single-task measurements cannot predict the full batch requirement. CPUs may be faster for small matrices.

### Fine-grid batch performance for ¹⁸F

The batch uses `12 0.75 24 0.75` for nr, dr, nz and dz. It includes three unconstrained candidates and one constrained point. The CPU run used three workers. Both GPU modes ran separately on the same RTX PRO 4000.

| Backend | Batch time (s) | Host RSS (MiB) | GPU memory (MiB) | Max energy difference vs. CPU (MeV) |
|---|---:|---:|---:|---:|
| CPU | 6542 | 3322 | — | — |
| GPU, two streams | 1765 | 1377 | 6654 | 1.31×10⁻¹² |
| GPU, merged across configurations | 1784 | 1378 | 7006 | 1.31×10⁻¹² |

Two streams are the default. The merged run found only two opportunities to combine requests. These four tasks do not capture the peak memory of the full 18-point scan. Run `python -B LISE-Axial/batch_curve.py gpu bench` to reproduce the batch. Append `merge` to test merging in a fresh working directory.

## Unitary propagation

The full oscillator basis included shells through N=10. Each trajectory ran for 1,200 steps of 0.2 fm/c without a Jy constraint. The table reports maximum absolute deviations from the initial state. Jy was recorded every step and other quantities every ten steps.

| System | Max ΔJy (ℏ) | Max ΔE (keV) | Max particle number deviation | Max idempotency error |
|---|---:|---:|---:|---:|
| ¹⁶O+¹⁶O | 3.83×10⁻⁵ | 0.553 | 3.50×10⁻¹² | 1.28×10⁻¹² |
| ²⁰O+²⁰O | 4.15×10⁻⁵ | 0.798 | 1.65×10⁻⁵ | 1.46×10⁻¹² |

![Unconstrained oxygen collision trajectories over 240 fm/c](validation/long240/stability.png)

[Parameters, trajectories and benchmark records](validation/long240/README.md). Set `DUAL_METHOD=unitary` to select the exponential midpoint method. Preserving the idempotency of the generalized density does not guarantee exact conservation of particle number, energy or Jy. These stability tests leave time-step convergence for long trajectories open.

## Known limitations

- Axial symmetry requires densities and external fields to remain invariant under rotation about z. Off-axis collisions, tilted rotation axes and triaxial shapes require additional spatial degrees of freedom.
- Vary grid spacing at fixed box size. Test box size, pairing regularization, candidate branches and time step independently. A small self-consistency residual does not establish convergence of physical observables. Report the average pairing gap and maximum local gap separately.
- The ¹⁸F envelope includes only the lowest candidates among the configurations searched. Independent solutions may switch states. Check overlaps and occupations when following a particular state.
- Single-nucleus inputs in the full-shell basis still carry truncation errors. Recheck the center of mass, momentum and intrinsic energy after mapping two nuclei. A ¹⁶O calculation with N≤10, RK4 and dt=0.2 fm/c produced nonfinite values. Unitarity alone cannot guarantee accurate energy or Jy.
- `run.py` requires a new output directory. `survey.py` writes to the specified file, and batch scripts may skip existing JSON results. Use a fresh directory after changing the input, backend or code. Remove hostnames and private paths before sharing logs.

## Origins and citation

LISE-Axial is an independent project derived from [LISE-hpc](https://github.com/qia7767/lise-hpc) at commit `26992f0` and [LANL/LISE](https://github.com/lanl/LISE/tree/89dfb2ab8456179ad6b97fb6669571799b2bd4f4). See [LICENSE](LICENSE) for upstream copyright notices, BSD-3-Clause terms and disclaimers. The upstream institutions do not endorse this project.

When publishing results, record the version or commit, full input card, numerical precision, hardware, software environment and convergence criteria. Cite the original methods and software used. For bug reports, include a minimal input, expected results and actual logs.

[Release notes](RELEASE.md)
