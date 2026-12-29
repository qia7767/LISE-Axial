"""Start both representations at a common Fermi profile. No RZ state is imported."""
import argparse
import json
from pathlib import Path
import numpy as np
from axial import Axial
from solver import scf, initial, fill
from matched import Lab, maximum
from run import observe


def seed(lab):
    fields = initial(lab.grid)
    phi = np.arange(lab.count)[:,None]*2*np.pi/lab.count
    def cart(radial,z):
        return np.array([(np.cos(phi)*radial).ravel(), (np.sin(phi)*radial).ravel(),
                         np.tile(z,lab.count)])
    scalar = np.tile(fields[:,0],(1,lab.count))
    surface = np.array([cart(y[1],y[2]) for y in fields])
    so = cart(fields[0,3],fields[0,4])
    delta = np.tile(fields[:,7],(1,lab.count))
    return scalar,surface,so,delta


def solve(lab,folder):
    fields = seed(lab)
    mu = [-12.5,-12.5]
    history = []
    trace = []
    for it in range(1,101):
        states = []
        for q,h in enumerate(lab.matrices(fields,[0.,0.])):
            # fill() counts each RZ block twice. Both partners already occur here.
            mu[q],x = fill([h],2*lab.grid.numbers[q],mu[q])
            states.append(x[0])
        obs,new,_,_ = lab.fields(states)
        residual = [a-b for a,b in zip(new,fields)]
        err = max(map(maximum,residual))
        trace.append([it,obs['energy_MeV'],*obs['NZ'],*obs['gaps_MeV'],err])
        print(*trace[-1],flush=True)
        if err < 1.e-8 and maximum(np.array(obs['NZ'])-lab.grid.numbers)<1.e-7:
            np.savetxt(folder/'cold.csv',trace,delimiter=',')
            return obs,states
        history.append(([a+.25*r for a,r in zip(fields,residual)],
                        np.concatenate([r.ravel() for r in residual])))
        history = history[-9:]
        a = np.stack([r for _,r in history])
        cov = a @ a.T
        c = np.linalg.solve(cov+1.e-13*np.trace(cov)*np.eye(len(a)),np.ones(len(a)))
        fields = [sum(v*f[i] for v,(f,_) in zip(c/c.sum(),history)) for i in range(4)]
    raise ArithmeticError('3D iteration failed')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--nr',type=int,default=3)
    p.add_argument('--spacing',type=float,default=10/6)
    a = p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    grid = Axial(a.nr,2*a.nr,a.spacing)
    lab = Lab(grid)
    obs,x = solve(lab,a.out)
    states,mu,log = scf(grid,tol=1.e-8,limit=150)
    np.savetxt(a.out/'axial.csv',log,delimiter=',')
    rz = observe(grid,states)
    err = max(maximum(lab.lift(sp)-y) for sp,y in zip(states,x))
    record = dict(axial=rz,lab=obs,max_state_error=err,nphi=lab.count,
                  H_dimension=4*lab.n,h=a.spacing,nr=a.nr)
    (a.out/'cold.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    if err > 1.e-6 or abs(obs['energy_MeV']-rz['energy_MeV'])>1.e-6:
        raise ArithmeticError(record)
