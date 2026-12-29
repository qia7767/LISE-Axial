"""Full 3D Fourier-Bessel check of the static O20 RZ fixed point, CPU only."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.special import jn_zeros, jv
from axial import Axial, B, ETA, W0, E2, bulk, RHO, PAIR
from solver import scf
from run import observe

CYCLIC = [(0,1,2),(1,2,0),(2,0,1)]


def maximum(a):
    return float(np.max(np.abs(a)))


def real(a, tol=1.e-9):
    if maximum(a.imag) > tol:
        raise ArithmeticError('broken reflection symmetry')
    return a.real.copy()


def contract(a,b):
    return np.einsum('ij,ij->i',a.conj(),b)


def weighted(a,w):
    return w[:,None]*a


class Lab:
    """Signed orbital modes, both spins, explicit x,y,z derivatives, no Omega blocks."""
    def __init__(self, grid, even_angles=False, phi_factor=1, cutoff=None):
        self.grid = grid
        r,z = grid.r,grid.z
        modes = []
        for l in range(-int(np.pi*grid.nr), int(np.pi*grid.nr)+1):
            for alpha in jn_zeros(abs(l),grid.nr+1):
                if alpha > np.pi*grid.nr:
                    break
                modes.extend((l,alpha,k) for k in range(1,grid.nz+1))
        if cutoff is not None:
            kmax,mmax=cutoff
            modes=[(l,a,k) for l,a,k in modes if abs(l)<=mmax and
                   (a/grid.radius)**2+(k*np.pi/grid.length)**2<=kmax**2]
        self.modes=modes
        self.n = n = len(modes)
        l,alpha,k = np.array(modes).T
        self.l = l
        order = abs(l)
        self.count = (int(4*max(order)+1)+int(even_angles))*phi_factor
        phi = np.arange(self.count)[:,None]*2*np.pi/self.count
        phase = np.exp(1j*phi*l)
        radial = np.outer(r,alpha/grid.radius)
        norm = np.sqrt(2/(np.pi*grid.length))/grid.radius/abs(jv(order+1,alpha))
        axial = np.outer(z/grid.length+.5,np.pi*k)
        base = jv(order,radial)*norm
        val = base*np.sin(axial)
        dr = (val*order/r[:,None] -
              alpha/grid.radius*jv(order+1,radial)*norm*np.sin(axial))
        dp = 1j*val*l/r[:,None]
        dz = base*np.cos(axial)*np.pi*k/grid.length
        def expand(v, a=phase):
            return (a[:,None,:]*v).reshape(-1,n)
        c,s = np.cos(phi)*phase,np.sin(phi)*phase
        self.f = expand(val)
        self.grad = [expand(dr,c)-expand(dp,s), expand(dr,s)+expand(dp,c), expand(dz)]
        self.w = np.tile(grid.w/self.count,self.count)
        self.t = B*sum(d.conj().T @ weighted(d,self.w) for d in self.grad)
        self.overlap_error = maximum(self.f.conj().T @ weighted(self.f,self.w)-np.eye(n))
        self.kinetic_error = maximum(self.t-np.diag(B*((alpha/grid.radius)**2+
                                                         (k*np.pi/grid.length)**2)))
        self.maps = []
        for block in grid.blocks:
            m = block.m
            pos = np.r_[np.where(l==m)[0], n+np.where(l==m+1)[0]]
            neg = np.r_[n+np.where(l==-m)[0], np.where(l==-m-1)[0]]
            sign = np.where(pos<n,1.,-1.)
            for idx,t in ((pos,np.ones(len(pos))),(neg,sign)):
                self.maps.append((np.r_[idx,idx+2*n],np.tile(t,2)))
        np.testing.assert_array_equal(np.sort(np.concatenate([m[0] for m in self.maps])),
                                      np.arange(4*n))

    def lift(self,blocks):
        full = np.zeros((4*self.n,4*self.n),dtype=np.result_type(*blocks))
        for i,(idx,t) in enumerate(self.maps):
            full[np.ix_(idx,idx)] = t[:,None]*blocks[i//2]*t
        return full

    def densities(self,x):
        # Spin trace and Pauli traces in the laboratory basis.
        n,f,d = self.n,self.f,self.grad
        uu,ud,du,dd = x[:n,:n], x[:n,n:2*n], x[n:2*n,:n], x[n:2*n,n:2*n]
        rho = uu+dd
        singlet = -.5*(x[:n,2*n:3*n]+x[n:2*n,3*n:])
        a = f @ rho
        density = real(contract(f,a))
        gr = np.array([2*contract(g,a).real for g in d])
        nu = real(contract(f,f @ singlet))
        current = np.zeros_like(gr)
        div = np.zeros(len(f))
        spin = (ud+du, 1j*(ud-du), uu-dd)
        for i,j,k in CYCLIC:
            a = f @ spin[k]
            current[i] -= contract(d[j],a).imag
            current[j] += contract(d[i],a).imag
            div += 2*contract(d[i],d[j] @ spin[k]).imag
        kinetic = np.vdot(self.t,rho).real
        return density, gr, nu, current, div, kinetic

    def fields(self,states):
        data = [self.densities(x) for x in states]
        rho,gr,nu,j,div,kinetic = [np.array(x) for x in zip(*data)]
        array = rho.reshape(2,self.count,-1)
        self.angular = maximum(array-array[:,:1])
        if self.angular > 1.e-10:
            raise ArithmeticError('nonaxisymmetric density outside Coulomb kernel domain')
        g,w = self.grid,self.w
        vc = np.tile(g.coul @ (g.w*array[1].mean(axis=0)),self.count)
        vx = -E2*np.cbrt(3*rho[1]/np.pi)
        e,n,p = bulk(*rho)
        scalar = [n,p+vc+vx]
        surface = 2*ETA*gr+W0*j.sum(axis=0)
        so = W0*gr.sum(axis=0)
        delta = g.g*nu
        parts = dict(kinetic=kinetic.sum(),bulk=w @ e,
                     surface=ETA*(w @ (gr**2).sum(axis=(0,1))),
                     coulomb=w @ (rho[1]*(.5*vc+.75*vx)),
                     spin_orbit=w @ (so*j.sum(axis=0)).sum(axis=0),
                     pairing=-g.g*(w @ (nu**2).sum(axis=0)))
        obs = dict(parts_MeV=parts, energy_MeV=sum(parts.values()),
                   so_div_MeV=-W0*(w @ (rho.sum(axis=0)*div.sum(axis=0))),
                   NZ=(rho @ w).tolist(), T_np=kinetic.tolist(),
                   gaps_MeV=(abs((rho*delta) @ w)/(rho @ w)).tolist(),
                   azimuthal_spread=self.angular)
        return obs,(scalar,surface,so,delta),rho,nu

    def matrices(self,fields,mu):
        f,d,w = self.f,self.grad,self.w
        scalar,surface,so,delta = fields
        # Independent Pauli construction of (grad rho x p).sigma
        spin = []
        for i,j,k in CYCLIC:
            a = -1j*f.conj().T @ (weighted(d[j],w*so[i])-weighted(d[i],w*so[j]))
            spin.append((a+a.conj().T)/2)
        sz,sx,sy = spin
        out = []
        for v,vgrad,gap,chem in zip(scalar,surface,delta,mu):
            a = f.conj().T @ sum(weighted(g,w*y) for g,y in zip(d,vgrad))
            h = self.t+a+a.conj().T+f.conj().T @ weighted(f,w*(v-chem))
            h = real(np.block([[h+sz,sx-1j*sy],[sx+1j*sy,h-sz]]))
            pair = np.kron(np.eye(2),real(f.conj().T @ weighted(f,w*gap)))
            out.append(np.block([[h,pair],[pair,-h]]))
        return out


def check(nr,spacing,regulator,folder,quad=1):
    start = time.process_time()
    grid = Axial(nr,2*nr,spacing,regulator=regulator,quad=quad)
    states,mu,log = scf(grid,tol=1.e-9,limit=160)
    d,t = grid.densities(states)
    h = grid.matrices(grid.functional(d,t)[0],mu)
    lab = Lab(grid)
    full = [lab.lift(sp) for sp in states]
    rz = observe(grid,states)
    print('3D basis ready',lab.n,rz,flush=True)
    frozen,fields,rho,nu = lab.fields(full)
    def diff(v,k):
        return maximum(v.reshape(2,lab.count,-1)-d[:,k,None,:])
    errors = dict(overlap=lab.overlap_error,T_matrix=lab.kinetic_error,
                  rho=diff(rho,RHO),nu=diff(nu,PAIR))
    print('3D frozen',frozen,errors,flush=True)
    next_states = []
    for q,a in enumerate(lab.matrices(fields,mu)):
        ref = lab.lift(h[q])
        errors['H%d'%q] = maximum(a-ref)
        errors['commutator%d'%q] = maximum(a @ full[q]-full[q] @ a)
        energies,vec = np.linalg.eigh(a)
        spectrum = np.sort(np.repeat(np.concatenate([np.linalg.eigvalsh(b) for b in h[q]]),2))
        errors['spectrum%d'%q] = maximum(energies-spectrum)
        occ = vec[:,:len(a)//2]
        x = occ @ occ.T
        next_states.append(x)
        errors['projector%d'%q] = maximum(x-full[q])
    updated,_,_,_ = lab.fields(next_states)
    print('3D update',updated,errors,flush=True)
    result = dict(nr=nr,h=spacing,regulator=regulator,g=grid.g,nphi=lab.count,quad=quad,
                  H_dimension=4*lab.n,mu=mu.tolist(),residual=log[-1,-1],
                  axial=rz,frozen=frozen,updated=updated,errors=errors,
                  cpu_seconds=time.process_time()-start)
    folder.mkdir(parents=True,exist_ok=True)
    (folder/'matched.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    np.savetxt(folder/'scf.csv',log,delimiter=',')
    if max(errors.values())>1.e-7:
        raise ArithmeticError(errors)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--nr',type=int,default=4)
    ap.add_argument('--quad',type=int,default=1)
    ap.add_argument('--spacing',type=float,default=1.25)
    ap.add_argument('--regulator',choices=['legacy','cylinder'],default='legacy')
    ap.add_argument('--out',type=Path,required=True)
    a = ap.parse_args()
    check(a.nr,a.spacing,a.regulator,a.out,a.quad)
