"""One static fixed-mu update per fresh Linux process for an apples-to-apples RSS test."""
import argparse
import json
import resource
from pathlib import Path
from time import process_time, perf_counter
import numpy as np
from axial import Axial
from matched import Lab
from run import observe


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.


def update(a):
    e,q = np.linalg.eigh(a)
    occ = q[:, :len(e)//2]
    return occ @ occ.T


def run(case,method):
    meta = json.loads((case/'summary.json').read_text())
    h = meta['input']['dx']
    nr = round(meta['radius_fm']/h)
    assert meta['boundary']=='wall' and meta['length_fm']==2*meta['radius_fm']
    start, cpu = perf_counter(), process_time()
    base = peak()
    g = Axial(nr,2*nr,h,regulator=meta['regulator'])
    with np.load(case/'static.npz') as seed:
        mu = seed['mu']
        blocks = [[seed['q%d_m%d'%(q,b.m)] for b in g.blocks] for q in range(2)]
        np.testing.assert_allclose(seed['r'],g.r,atol=1.e-12)
        np.testing.assert_allclose(seed['z'],g.z,atol=1.e-12)
    shared = peak()
    if method == '3d':
        lab = Lab(g)
        states = [lab.lift(sp) for sp in blocks]
        del blocks
        def fields(x):
            obs,f,*_ = lab.fields(x)
            return obs,f
        build = lab.matrices
    else:
        states = blocks
        del blocks
        def fields(x):
            f,parts = g.functional(*g.densities(x))
            return dict(parts_MeV=parts,energy_MeV=sum(parts.values())),f
        build = g.matrices
    basis = peak()
    initial,f = fields(states)
    np.testing.assert_allclose(initial['energy_MeV'],meta['energy_MeV'],atol=1.e-8,rtol=0.)
    ham = build(f,mu)
    assembled = peak()
    if method == '3d':
        new = [update(a) for a in ham]
    else:
        new = [[update(a) for a in species] for species in ham]
    solved = peak()
    del ham,states,f
    obs = fields(new)[0] if method=='3d' else observe(g,new)
    total = peak()
    np.testing.assert_allclose(obs['NZ'],[12,8],atol=1.e-6,rtol=0.)
    dims = [2*b.size for b in g.blocks]
    return dict(case=case.name, method=method, h=h, D=2*g.radius,
                seconds=perf_counter()-start,cpu_seconds=process_time()-cpu,
                block_dims=dims, dense_dim=2*sum(dims),
                matrix_MiB=8*(sum(i*i for i in dims) if method=='2d' else (2*sum(dims))**2)/2**20,
                baseline_MiB=base,with_seed_MiB=shared,with_basis_MiB=basis,
                assembled_MiB=assembled,solved_MiB=solved,peak_MiB=total,obs=obs)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('case',type=Path)
    p.add_argument('method',choices=['2d','3d'])
    args = p.parse_args()
    print(json.dumps(run(args.case,args.method),indent=2,allow_nan=False))
