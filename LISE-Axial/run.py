"""Run axial LISE from a static LISE input, using CPU NumPy/LAPACK only."""
import argparse
import json
import os
import platform
import sys
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import scipy
from axial import Axial, RHO, PAIR
from solver import scf, evolve
from moments import moments, COLUMNS

DEFAULT = Path(__file__).resolve().parents[1]/'LISE-TESTS/O20/Static/input_file.txt'


def peak_rss_mib():
    """High-water RSS for this process, including Python and BLAS. Linux reports KiB."""
    if not sys.platform.startswith('linux'):
        return None
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.


def read_input(path):
    params = {}
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        row = line.split('#')[0].split()
        if not row:
            continue
        if len(row) != 2 or row[0] in params:
            raise ValueError('Bad input line: '+line)
        params[row[0]] = row[1] if row[0] in ('mode','boundary','regulator') else float(row[1])
    if 'nr' in params or 'dr' in params:
        if not {'nr','dr','nz','dz'} <= params.keys() or {'nx','dx','ny','dy'} & params.keys():
            raise ValueError('Use nr dr nz dz without Cartesian keys')
        params['nx'] = 2*params['nr']
        params['dx'] = params['dr']
    if 'nx' in params and 'dx' in params:
        for k in ('ny','nz'):
            params.setdefault(k,params['nx'])
        for k in ('dy','dz'):
            params.setdefault(k,params['dx'])
    for key,choices in [('mode',('gpv','is0','is2','is3')),
                        ('boundary',('wall','periodic','periodic-low','periodic-high')),
                        ('regulator',('legacy','cylinder','matched'))]:
        if key in params and params[key] not in choices:
            raise ValueError('Invalid '+key)
    required = dict(force=7, pairing=1, coulomb=1, iext=0, imass=0, icm=0,
                    irun=0, resc_dens=0, alpha_pairing=0)
    for key, expected in required.items():
        if params.get(key, expected) != expected:
            raise ValueError('Axial implementation requires %s=%d' % (key, expected))
    allowed = set(required) | set('N Z nx ny nz dx dy dz niter alpha_mix ecut p q mb nb '
                                  'isymm broyden print_wf'.split())
    allowed.update('nr dr mode boundary regulator steps dt eta gpv_scale'.split())
    if params.keys()-allowed or not np.isfinite([v for v in params.values() if not isinstance(v,str)]).all():
        raise ValueError('Unknown or invalid parameter: '+str(params.keys()-allowed))
    if 'steps' in params:
        if not params['steps'].is_integer() or params['steps']<0:
            raise ValueError('Invalid steps')
        params['steps'] = int(params['steps'])
    for key in ('nx', 'ny', 'nz', 'N', 'Z', 'niter'):
        if params[key] < 1 or not params[key].is_integer():
            raise ValueError('Invalid '+key)
        params[key] = int(params[key])
    if params['nx'] != params['ny'] or params['nx'] % 2:
        raise ValueError('Require nx=ny even')
    if params['N'] % 2 or params['Z'] % 2:
        raise ValueError('Only even-even systems supported')
    if not (params['dx'] == params['dy'] > 0 and params['dz'] > 0):
        raise ValueError('Require dx=dy>0 and dz>0')
    params.update(nr=params['nx']//2,dr=params['dx'])
    if not 0 < params['alpha_mix'] <= 1:
        raise ValueError('Require 0 < alpha_mix <= 1')
    return params


def save_state(path, grid, states, mu):
    arrays = {'q%d_m%d' % (q, b.m): x for q, species in enumerate(states)
              for b, x in zip(grid.blocks, species)}
    np.savez(path, mu=mu, r=grid.r, z=grid.z, w=grid.w, numbers=grid.numbers,
             shape=grid.shape, **arrays)


def observe(grid, states):
    d, kinetic = grid.densities(states)
    f, parts = grid.functional(d, kinetic)
    rho = d[:, RHO].real
    number = rho @ grid.w
    r2 = grid.r**2+grid.z**2
    q20 = grid.w @ ((2*grid.z**2-grid.r**2)*rho.sum(axis=0))
    return dict(energy_MeV=sum(parts.values()), parts_MeV=parts, NZ=number.tolist(),
                rms_fm=np.sqrt((rho @ (grid.w*r2))/number).tolist(), Q20_fm2=q20,
                moments=dict(zip(COLUMNS.split(),moments(grid,rho))),
                gaps_MeV=(abs((rho*f[:, PAIR]) @ grid.w)/number).tolist())


def drift(series):
    return np.max(abs(series-series[0]), axis=0)


def export_gpv(folder, rows, eta, mass, mu_n, nr, nz, spacing, dz, gpv_scale=0.):
    """Eight-column LISE GPV segment consumed by LISE-TESTS/O20/GPV/spectrum.py."""
    folder.mkdir()
    header = ('eta %.17g stride 1 dt %.17g A %d mu_n %.17g axial %d %d spacing %.17g force 7'
              % (eta, rows[1, 1], mass, mu_n, nr, nz, spacing))
    if gpv_scale:
        header += ' gpv_scale_MeV %.17g'%gpv_scale
    if dz!=spacing:
        header += ' dz %.17g'%dz
    np.savetxt(folder/'gpv_response_0.dat', rows[:, :8], fmt='%.17g',
               header=header+'\nstep t_fm_c N Z ReK ImK FX FY')


def benchmark(grid, states, mu, steps, dt, out, mode='gpv', amplitude=1.e-4, gpv_scale=0.):
    results = {}
    for name, eta in [('zero', 0.), ('plus', amplitude), ('minus', -amplitude)]:
        start, cpu = perf_counter(), process_time()
        diagnostics = []
        final, rows = evolve(grid, states, mu, eta, steps, dt, mode, diagnostics, gpv_scale)
        elapsed, used = perf_counter()-start, process_time()-cpu
        np.savetxt(out/(name+'_moments.dat'),diagnostics,fmt='%.17g',header='step t_fm_c '+COLUMNS)
        header = 'step t_fm_c N Z '+('ReK ImK FX FY' if mode=='gpv' else mode)+' E_MeV'
        np.savetxt(out/(name+'.dat'), rows, fmt='%.17g',header=header)
        if mode=='gpv':
            export_gpv(out/name, rows, eta, sum(grid.numbers), mu[0], grid.nr,
                       grid.nz, grid.dr, grid.dz, gpv_scale)
        save_state(out/(name+'.npz'), grid, final, mu)
        drifts = drift(rows[:, [2, 3, -1]])
        results[name] = dict(eta=eta, seconds=elapsed, cpu_seconds=used,
                             max_drift_N_Z_E=drifts.tolist(), initial=rows[0].tolist(),
                             last=rows[-1].tolist())
        if mode=='gpv':
            results[name]['max_FX_FY_change']=drift(rows[:, 6:8]).tolist()
        elif name=='plus':
            plus=rows[:,4].copy()
        elif name=='minus':
            np.savetxt(out/'response.dat',np.column_stack((rows[:,1],(plus-rows[:,4])/(2*amplitude))),
                       header='t_fm_c dQ_deta_'+mode)
        print(name, 'max drift N Z E', drifts, 'seconds', elapsed, flush=True)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=DEFAULT)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu',
                   help='static eigensolver and projection only')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--nx', type=int, help='square section: nr=nx/2 and nz=nx')
    p.add_argument('--nr', type=int, help='radius in units of dr')
    p.add_argument('--dr', type=float)
    p.add_argument('--dz', type=float)
    p.add_argument('--regulator', choices=['legacy','cylinder','matched'])
    p.add_argument('--boundary', choices=['wall','periodic','periodic-low','periodic-high'],
                   default=None)
    p.add_argument('--dx', '--spacing', dest='spacing', type=float,
                   help='common dr=dz in fm')
    p.add_argument('--nz', type=int, help='length in units of dz (default nz)')
    p.add_argument('--quad', type=int, default=1, help='quadrature refinement factor')
    p.add_argument('--steps', type=int, help='steps per trajectory')
    p.add_argument('--dt', type=float)
    p.add_argument('--mode', choices=['gpv','is0','is2','is3'])
    p.add_argument('--eta', type=float)
    p.add_argument('--gpv-scale', type=float, help='S f S scale in MeV (0 disables smoothing)')
    p.add_argument('--tol', type=float, default=1.e-7)
    args = p.parse_args()
    inp = read_input(args.input)
    for k,v in dict(steps=0,dt=.008415760507937044,mode='gpv',eta=1.e-4,gpv_scale=0.,
                    boundary='wall',regulator='legacy').items():
        if getattr(args,k) is None:
            setattr(args,k,inp.get(k,v))
        inp[k] = getattr(args,k)
    if not np.isfinite(args.gpv_scale) or args.gpv_scale < 0 or (args.gpv_scale and args.mode!='gpv'):
        p.error('gpv_scale must be nonnegative and GPV only')
    if not np.isfinite(args.eta) or args.eta<=0:
        p.error('eta must be finite and positive')
    if args.nx is not None:
        if args.nx < 2 or args.nx % 2 or args.nr is not None or args.nz is not None:
            p.error('Use an even positive --nx without --nr or --nz')
        args.nr, args.nz = args.nx//2, args.nx
    if args.spacing is not None and (args.dr is not None or args.dz is not None):
        p.error('Use --dx or --dr/--dz separately')
    dr = inp['dr'] if args.dr is None else args.dr
    dz = inp['dz'] if args.dz is None else args.dz
    if args.spacing is not None:
        dr = dz = args.spacing
    if not np.isfinite([dr,dz]).all() or min(dr,dz)<=0:
        p.error('Invalid dr or dz')
    if dr!=dz and args.regulator!='cylinder':
        p.error('Unequal dr and dz require regulator cylinder')
    nr = inp['nr'] if args.nr is None else args.nr
    nz = inp['nz'] if args.nz is None else args.nz
    inp.update(nr=nr,dr=dr,nz=nz,dz=dz,nx=2*nr,ny=2*nr,dx=dr,dy=dr)
    if (min(nr, nz, args.quad) < 1 or args.steps < 0 or min(args.dt, args.tol) <= 0
            or not np.isfinite([args.dt, args.tol]).all()):
        p.error('Invalid grid, step count, timestep or tolerance')
    xp = np
    backend = dict(device=args.device)
    if args.device=='cuda':
        import cupy as xp
        import cupyx
        cupyx.seterr(linalg='raise')
        props = xp.cuda.runtime.getDeviceProperties(xp.cuda.runtime.getDevice())
        backend.update(gpu=props['name'].decode(),cupy=xp.__version__)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    start, cpu = perf_counter(), process_time()
    grid = Axial(nr, nz, dr, (inp['N'], inp['Z']), args.quad, args.regulator,
                 args.boundary,dz=dz)
    states, mu, log = scf(grid, inp['niter'], inp['alpha_mix'], args.tol, True,xp=xp)
    elapsed, used = perf_counter()-start, process_time()-cpu
    summary = dict(backend=backend,host=platform.node(), python=platform.python_version(), numpy=np.__version__,
                   scipy=scipy.__version__, command=sys.argv, input=inp,
                   environment={key: os.getenv(key) for key in
                                ['CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS',
                                 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']},
                   regulator=args.regulator, g_abs=grid.g, boundary=args.boundary,
                   radius_fm=grid.radius, length_fm=grid.length, quadrature=grid.shape,
                   HFB_dimensions=[2*b.size for b in grid.blocks],
                   iterations=len(log), residual=log[-1, -1], mu_MeV=mu.tolist(),
                   static_seconds=elapsed, static_cpu_seconds=used, **observe(grid, states))
    np.savetxt(out/'scf.csv', log, delimiter=',', fmt='%.17g',
               header='iteration,E,N,Z,mu_n,mu_p,gap_n,gap_p,field_residual')
    save_state(out/'static.npz', grid, states, mu)
    d, _ = grid.densities(states)
    np.savetxt(out/'density.csv', np.column_stack((grid.r, grid.z, grid.w,
                                                   d[:, RHO].T, d[:, PAIR].T)),
               delimiter=',', header='r,z,dV,rho_n,rho_p,nu_n,nu_p')
    if args.steps:
        summary['td'] = benchmark(grid, states, mu, args.steps, args.dt, out,args.mode,args.eta,args.gpv_scale)
    summary['peak_rss_MiB'] = peak_rss_mib()
    (out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    print(out/'summary.json')


if __name__ == '__main__':
    main()
