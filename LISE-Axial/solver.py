"""Self-consistent axial HFB and unitary time stepping."""
import numpy as np
from scipy.optimize import brentq
from axial import HBARC, RHO, DR, DZ, PAIR, backend
from moments import form, moments


def fill(blocks, target, guess, parity=None, xp=np):
    """Determine a chemical potential at fixed fields, using all negative states."""
    if parity is not None:
        # Odd/even z modes have opposite signatures for opposite spins.
        # Only split if no physical coupling across the two sectors is lost.
        indices = []
        pieces = []
        for matrix, signs in zip(blocks, parity):
            mask = np.tile(signs, 2)
            i, j = np.flatnonzero(mask), np.flatnonzero(~mask)
            if np.max(abs(matrix[np.ix_(i, j)])) > 1.e-11:
                return fill(blocks, target, guess, xp=xp)
            indices.extend((i, j))
            pieces.extend((matrix[np.ix_(i, i)], matrix[np.ix_(j, j)]))
        mu, states = fill(pieces, target, guess, xp=xp)
        result = [np.zeros_like(h) for h in blocks]
        for pos, (idx, state) in enumerate(zip(indices, states)):
            result[pos//2][np.ix_(idx, idx)] = state
        return mu, result
    resident = backend(blocks[0]) is not np
    last = []
    if xp is not np:
        blocks = [xp.asarray(h) for h in blocks]
        signs = [xp.asarray(np.repeat([-1.,1.],len(h)//2)) for h in blocks]
    def project():
        if resident:
            return [q @ q.T for q in last]
        if xp is np:
            return last
        return [xp.asnumpy(q @ q.T) for q in last]
    def mismatch(mu):
        last.clear()
        number = 0.
        for index,h in enumerate(blocks):
            n = len(h)//2
            matrix = h.copy()
            if xp is np:
                matrix.flat[::2*n+1] += np.r_[np.full(n, -mu), np.full(n, mu)]
            else:
                matrix.reshape(-1)[::2*n+1] += mu*signs[index]
            _, q = xp.linalg.eigh(matrix)
            occupied = q[:, :n]
            number += 2*xp.sum(occupied[:n]**2)
            last.append(occupied @ occupied.T if xp is np else occupied)
        return float(number)-target

    diff = mismatch(guess)
    if abs(diff) < 1.e-10:
        return guess, project()
    step = -np.sign(diff)*max(.1, abs(diff))
    for _ in range(20):
        if mismatch(guess+step)*diff <= 0:
            break
        step *= 2
    else:
        raise RuntimeError('Cannot bracket chemical potential')
    mu = brentq(mismatch, *sorted((guess, guess+step)), xtol=2.e-13)
    if abs(mismatch(mu)) > 1.e-7:
        raise RuntimeError('Discontinuous filling. Check pairing and basis.')
    return mu, project()


def initial(grid):
    """Start with a smooth Fermi profile for each species and a finite gap."""
    d = np.zeros((2, 8, len(grid.w)))
    radius = np.hypot(grid.r, grid.z)
    f = 1/(1+np.exp((radius-1.14*sum(grid.numbers)**(1/3))/.52))
    for a, number in enumerate(grid.numbers):
        rho = f*number/(grid.w @ f)
        d[a, RHO] = rho
        d[a, DR] = -rho*(1-f)*grid.r/(.52*radius)
        d[a, DZ] = -rho*(1-f)*grid.z/(.52*radius)
        d[a, PAIR] = 2.0*f/grid.g
    return grid.functional(d, 0.)[0]


def scf(grid, limit=100, mix=.25, tol=1.e-7, verbose=False, xp=np):
    fields = initial(grid)
    mu = [-12.5, -12.5]
    history = []
    log = []
    parity = None
    if grid.boundary == 'wall' and grid.nz % 2 == 0 and not getattr(grid,'ragged',False):
        parity = [((np.arange(b.size)%2 == 0) ^ (np.arange(b.size) >= b.split))
                  for b in grid.blocks]
    for it in range(1, limit+1):
        states = []
        for a, blocks in enumerate(grid.matrices(fields, (0., 0.))):
            mu[a], species = fill(blocks, grid.numbers[a], mu[a], parity, xp)
            states.append(species)
        d, kinetic = grid.densities(states)
        new, parts = grid.functional(d, kinetic)
        residual = new-fields
        norm = abs(residual).max()
        number = d[:, RHO] @ grid.w
        gaps = (new[:, PAIR]*d[:, RHO]) @ grid.w/number
        log.append([it, sum(parts.values()), *number, *mu, *gaps, norm])
        if verbose:
            print('%3d E=%13.7f N=%.9f Z=%.9f mu=%9.5f,%9.5f gap=%9.5f,%9.5f res=%.3g'
                  % tuple(log[-1]), flush=True)
        if not np.isfinite(log[-1]).all():
            raise FloatingPointError('Non-finite HFB result')
        if norm < tol and abs(number-grid.numbers).max() < 1.e-7:
            return states, np.array(mu), np.array(log)
        # Pulay mixing of all coupled local fields, including both pair fields.
        history.append((fields+mix*residual, residual.ravel()))
        history = history[-9:]
        errors = np.stack([r for _, r in history])
        overlap = errors @ errors.T
        overlap += np.eye(len(history))*np.trace(overlap)*1.e-13
        c = np.linalg.solve(overlap, np.ones(len(history)))
        fields = sum(x*f for x, (f, _) in zip(c/c.sum(), history))
    raise RuntimeError('SCF failed after %d iterations, residual %.3g' % (limit, norm))


def rotate(state, generator, scale):
    xp=backend(state)
    e, u = xp.linalg.eigh(generator)
    unitary = (u*xp.exp(-1j*scale*e)) @ u.conj().T
    return unitary @ state @ unitary.conj().T


def gpv_matrices(grid, scale):
    # S f S in the kinetic eigenbasis. Neither the EDF nor the state space changes.
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Expected a positive GPV scale in MeV')
    matrices = []
    for b in grid.blocks:
        xp = backend(b.t)
        s = xp.tile(xp.exp(-b.t/(2*scale)), 2)
        matrices.append(s[:, None]*b.probe(grid.w*grid.probe)*s)
    return matrices


def gpv_moment(matrices, states):
    # Trace in the positive-Omega basis, with the same singlet convention as PAIR.
    return -sum((g[:len(x)//2, len(x)//2:]*x[:len(x)//2, len(x)//2:]).sum()
                for g, x in zip(matrices, states[0]))


def kick(grid, states, eta, mode='gpv', matrices=None):
    # The two spin signs in gpv.h become identical in the time-reversed hole basis.
    result = [[x.astype(complex) for x in sp] for sp in states]
    if eta and mode!='gpv':
        wf = grid.w*form(grid, mode)
        for i,b in enumerate(grid.blocks):
            generator = b.probe(wf, density=True)
            for sp in result:
                sp[i] = rotate(sp[i], generator, eta)
    elif eta and matrices is not None:
        result[0] = [rotate(x, g, eta) for x, g in zip(result[0], matrices)]
    elif eta:
        result[0] = [rotate(x, b.probe(grid.w*grid.probe), eta)
                     for x, b in zip(result[0], grid.blocks)]
    return result


def advance(states, h, dt):
    return [[rotate(x, a, dt/HBARC) for x, a in zip(sp, matrices)]
            for sp, matrices in zip(states, h)]


def evolve(grid, seed, mu, eta, steps, dt, mode='gpv', diagnostics=None, gpv_scale=0.):
    """Exponential midpoint rule, recomputing all mean fields at the half step."""
    if gpv_scale and mode != 'gpv':
        raise ValueError('Smoothing is only available for GPV')
    matrices = gpv_matrices(grid, gpv_scale) if gpv_scale else None
    states = kick(grid, seed, eta, mode, matrices)
    probe = grid.probe if mode=='gpv' else form(grid,mode)
    rows = []
    for step in range(steps+1):
        d, kinetic = grid.densities(states)
        f, parts = grid.functional(d, kinetic)
        k = gpv_moment(matrices, states) if matrices else (grid.w*probe) @ d[0, PAIR]
        if diagnostics is not None:
            rho = d[:, RHO].real
            diagnostics.append([step,step*dt,*moments(grid,rho)])
        if mode!='gpv':
            # Use the same lab-frame operator for perturbation and response.
            k = (grid.w*probe) @ d[:, RHO].real.sum(axis=0)
        obs = [k.real,k.imag,-2*k.real,-2*k.imag] if mode=='gpv' else [k]
        rows.append([step, step*dt, *(d[:, RHO].real @ grid.w), *obs, sum(parts.values())])
        if not np.isfinite(rows[-1]).all():
            raise FloatingPointError('Non-finite TDHFB result')
        if step < steps:
            half = advance(states, grid.matrices(f, mu), dt/2)
            fmid, _ = grid.functional(*grid.densities(half))
            states = advance(states, grid.matrices(fmid, mu), dt)
    return states, np.array(rows)
