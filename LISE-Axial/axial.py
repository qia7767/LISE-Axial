"""CPU axial SeaLL1 HFB/TDHFB. Species order n,p. Lengths in fm, energies in MeV."""
import numpy as np
from scipy.special import ellipk, jn_zeros, jv, jvp

HBARC = 197.3269631
B = HBARC**2 / (938.272013 + 939.565346)
E2 = HBARC / 137.035999679

# LISE-SLDAsolver/make_potentials.c, force 7, rows in (a,b,c) order
ABC = np.array([[0., -684.524043779, 827.26287841],
                [64.2474102072, 119.862146959, -256.492703921],
                [-96.8354102072, 449.22189682, -461.650174489]])
ETA, W0 = 81.3917529003, 73.5210618422
RHO, DR, DZ, JR, JZ, SPIN, CURL, PAIR = range(8)


def backend(x):
    if hasattr(x, '__cuda_array_interface__'):
        import cupy
        return cupy
    return np


def join(a,b,c,d):
    xp=backend(a)
    return xp.vstack((xp.hstack((a,b)),xp.hstack((c,d))))


def bulk(n, p):
    """SeaLL1 in powers of asymmetry. Return energy density and both derivatives."""
    xp = backend(n)
    t = xp.maximum(n+p, 1.e-24)
    x = (n-p)/t
    energy = un = up = 0.
    for i, row in enumerate(ABC):
        k = 2*i
        for j, coeff in enumerate(row):
            power = (5+j)/3.
            f = coeff*t**(power-1)
            energy += t*f*x**k
            common = (power-k)*f*x**k
            split = k*f*x**(k-1) if k else 0.
            un += common+split
            up += common-split
    return energy, un, up


def coulomb(r, z, dr, dz):
    """Angular average of e^2/|x-x'|. Integrate the diagonal log over a cell."""
    s2 = (r[:, None]+r)**2 + (z[:, None]-z)**2
    m = 4*r[:, None]*r/s2
    np.fill_diagonal(m, 0.)
    kernel = (2*E2/np.pi)*ellipk(m)/np.sqrt(s2)
    a, b = dr/2, dz/2
    avg_log = (np.log(np.hypot(a, b))-1.5 +
               .5*(a/b*np.arctan(b/a)+b/a*np.arctan(a/b)))
    np.fill_diagonal(kernel, E2/(np.pi*r)*(np.log(8*r)-avg_log))
    return kernel


def diag(a, b):
    xp = backend(a)
    if xp is not np:
        return xp.sum(a*b,axis=1)
    return xp.einsum('ij,ij->i', a, b)


def multiply(a,b):
    if hasattr(a,'__cuda_array_interface__'):
        from graph_blas import active
        handle=active.get()
        if handle is not None:
            return handle(a,b)
    return a @ b


def sandwich(a, f, b):
    return multiply(a.T,f[:, None]*b)


class Block:
    """Positive Omega=m+1/2 and its reflected partner. Basis includes 1/sqrt(2 pi)."""
    def __init__(self, m, grid, roots, next_roots):
        self.m = m
        r, z = grid.r, grid.z
        length, radius = grid.length, grid.radius
        if grid.boundary == 'wall':
            kz = np.arange(1, grid.nz+1)*np.pi/length
            phase = np.outer(z+length/2, kz)
            sin = np.sin(phase)*np.sqrt(2/length)
            cos = np.cos(phase)*kz*np.sqrt(2/length)
        else:
            # Real periodic basis: constant, sin(kz), cos(kz), ...
            # For even nz retain just cos at Nyquist, or bracket with both/neither.
            count = grid.nz + {'periodic': 0, 'periodic-low': -1,
                               'periodic-high': 1}[grid.boundary]
            j = np.arange(count)
            kz = ((j+1)//2)*(2*np.pi/length)
            odd = j%2 == 1
            if count%2 == 0:
                odd[-1] = False
            phase = np.outer(z, kz)
            sin = np.where(odd, np.sin(phase), np.cos(phase))*np.sqrt(2/length)
            sin[:, 0] = 1/np.sqrt(length)
            cos = np.where(odd, np.cos(phase), -np.sin(phase))*kz*np.sqrt(2/length)

        def component(l, zeros):
            kr = zeros/radius
            norm = 1/(np.sqrt(np.pi)*radius*np.abs(jv(l+1, zeros)))
            arg = np.outer(r, kr)
            f = jv(l, arg)*norm
            df = jvp(l, arg)*kr*norm
            def tensor(x, y):
                return (x[:, :, None]*y[:, None, :]).reshape(len(r), -1)
            return (tensor(f, sin), tensor(df, sin), tensor(f, cos),
                    B*(kr[:, None]**2+kz**2).ravel())

        u, ur, uz, tu = component(m, roots)
        d, dr, dz, td = component(m+1, next_roots)
        self.t = np.r_[tu, td]
        self.size = len(self.t)
        self.split = len(tu)
        self.comp = [(slice(0, len(tu)), u, ur, uz, m/r),
                     (slice(len(tu), None), d, dr, dz, -(m+1)/r)]
        self.minus = ur - (m/r)[:, None]*u
        self.plus = dr + ((m+1)/r)[:, None]*d

    def accumulate(self, state, out):
        xp = backend(state)
        # Negative-energy generalized projector in (u_up,u_dn,v_dn,-v_up).
        # Reflection in a plane through z doubles the even observables even in TD.
        k = self.size
        rho, anomalous = state[:k, :k], -state[:k, k:]
        # NumPy strided real/imag views of complex arrays bypass BLAS on older builds.
        real = xp.ascontiguousarray(rho.real)
        complex_state = xp.iscomplexobj(state)
        if complex_state:
            imag = xp.ascontiguousarray(rho.imag)
        for s, f, fr, fz, az in self.comp:
            a = multiply(f,real[s,s])
            density = 2*diag(a, f)
            out[RHO] += density
            out[DR] += 4*diag(a, fr)
            out[DZ] += 4*diag(a, fz)
            out[JR] += az*density
            out[PAIR] += diag(multiply(f,anomalous[s,s]), f)
            if complex_state:
                out[CURL] += 4*diag(multiply(fr,imag[s,s]), fz)
        (_, u, _, uz, _), (_, d, _, dz, _) = self.comp
        cross = real[:self.split, self.split:]
        a, b = multiply(u,cross), multiply(d,cross.T)
        out[JR] += 2*(diag(a, dz)-diag(b, uz))
        out[JZ] += 2*(diag(b, self.minus)-diag(a, self.plus))
        if complex_state:
            out[SPIN] -= 4*diag(multiply(u,imag[:self.split,self.split:]), d)
        return 2*xp.sum(self.t*rho.diagonal().real) if xp is not np else 2*self.t @ rho.diagonal().real

    def matrix(self, weighted):
        """Adjoint of accumulate, including the time-odd s_phi (curl j)_phi."""
        xp = backend(weighted)
        v, vr, vz, wr, wz, spin, curl = weighted[:PAIR].real
        h = xp.diag(self.t).astype(weighted.dtype)
        delta = xp.zeros_like(h)
        for s, f, fr, fz, az in self.comp:
            g = vr[:, None]*fr + vz[:, None]*fz
            a = multiply(f.T,g)
            h[s, s] += sandwich(f, v+az*wr, f)+a+a.T
            delta[s, s] = sandwich(f, weighted[PAIR], f)
            if xp.iscomplexobj(weighted):
                a = sandwich(fz, curl, fr)
                h[s, s] -= 1j*(a-a.T)
        (i, u, _, uz, _), (j, d, _, dz, _) = self.comp
        mix = .5*(sandwich(u, wr, dz)-sandwich(uz, wr, d)
                  +sandwich(self.minus, wz, d)-sandwich(u, wz, self.plus))
        if xp.iscomplexobj(weighted):
            mix = mix - 1j*sandwich(u, spin, d)
        h[i, j], h[j, i] = mix, mix.conj().T
        return join(h,delta,delta.conj().T,-h.conj())

    def probe(self, wf, density=False):
        xp = backend(wf)
        fmat = xp.zeros((self.size, self.size))
        for s, f, *_ in self.comp:
            fmat[s, s] = sandwich(f, wf, f)
        zero = xp.zeros_like(fmat)
        if density:
            return join(fmat,zero,zero,-fmat)
        return join(zero,fmat,fmat,zero)


def coupling(spacing, regulator, dz=None):
    # Integral of 1/(2 B k^2) over the retained momentum domain, divided by (2pi)^3.
    factors = {'legacy': 2.442749/2, 'cylinder': np.pi/4 + np.log(2)/2}
    if dz is not None and dz != spacing:
        if regulator != 'cylinder':
            raise ValueError('Unequal dr and dz require regulator cylinder')
        # Cylinder radius pi/dr and half-height pi/dz, in units of pi/dr.
        a = spacing/dz
        factors['cylinder'] = np.arctan(a) + .5*a*np.log1p(1/a**2)
    return 1/(1/230. + factors[regulator]/(4*np.pi*B*spacing))


class Axial:
    def __init__(self, nr, nz, spacing, numbers=(12, 8), quad=1, regulator='legacy',
                 boundary='wall', dz=None):
        if boundary != 'wall' and nz%2:
            raise ValueError('Use even nz for the periodic boundary controls')
        self.boundary = boundary
        self.nr, self.nz, self.spacing = nr, nz, spacing
        self.dr, self.dz = spacing, spacing if dz is None else dz
        if not np.isfinite([self.dr,self.dz]).all() or min(self.dr,self.dz)<=0:
            raise ValueError('Require positive finite dr and dz')
        self.radius, self.length = nr*self.dr, nz*self.dz
        self.g = coupling(self.dr, "legacy" if regulator=="matched" else regulator, self.dz)
        self.numbers = np.array(numbers)
        # Gauss integration in r, midpoint trigonometric quadrature in z.
        self.shape = ((3*nr+6)*quad, (2*nz+1)*quad)
        x, w = np.polynomial.legendre.leggauss(self.shape[0])
        dz = self.length/self.shape[1]
        self.r = np.repeat((x+1)*self.radius/2, self.shape[1])
        dr = np.repeat(w*self.radius/2, self.shape[1])
        self.z = np.tile((np.arange(self.shape[1])+.5)*dz-self.length/2, self.shape[0])
        self.w = 2*np.pi*self.r*dr*dz
        self.coul = coulomb(self.r, self.z, dr, dz)
        self.blocks = []
        def roots(m):
            zeros = jn_zeros(m, nr)
            return zeros[zeros <= np.pi*nr]
        m, current = 0, roots(0)
        while len(current):
            following = roots(m+1)
            self.blocks.append(Block(m, self, current, following))
            current, m = following, m+1
        if max(numbers) >= 2*sum(b.size for b in self.blocks):
            raise ValueError("Too few basis states for requested nucleus")
        if regulator=="matched":
            from pair_match import match_pair
            self.g = match_pair(self, B, self.g)
        self.probe = 1/(1+np.exp((np.hypot(self.r, self.z) -
                                  (1.27*sum(numbers)**(1/3)+4))/.5))

    def densities(self, states):
        xp = backend(states[0][0])
        d = xp.zeros((2, 8, len(self.w)), dtype=states[0][0].dtype)
        kinetic = 0.
        for a, species in enumerate(states):
            for block, state in zip(self.blocks, species):
                kinetic += block.accumulate(state, d[a])
        return d, kinetic

    def functional(self, d, kinetic, energy=True):
        """Discrete energy and its derivatives, before quadrature weights."""
        xp = backend(d)
        n, p = d[:, RHO].real
        volume, un, up = bulk(n, p)
        fields = xp.zeros_like(d)
        fields[0, RHO],fields[1, RHO] = un, up
        vc = multiply(self.coul,(self.w*p)[:,None])[:,0]
        vx = -E2*xp.cbrt(3*p/xp.pi)
        fields[1, RHO] += vc+vx
        gr = d[:, DR:DZ+1].real
        j = d[:, JR:JZ+1].real.sum(axis=0)
        spin, curl = d[:, SPIN:CURL+1].real.sum(axis=0)
        fields[:, DR:DZ+1] = 2*ETA*gr + W0*j
        fields[:, JR:JZ+1] = W0*gr.sum(axis=0)
        fields[:, SPIN] = -W0*curl
        fields[:, CURL] = -W0*spin
        fields[:, PAIR] = self.g*d[:, PAIR]
        if not energy:return fields,{}
        parts = dict(kinetic=kinetic, bulk=self.w @ volume,
                     surface=ETA*(self.w @ (gr**2).sum(axis=(0, 1))),
                     spin_orbit=W0*(self.w @ ((gr.sum(axis=0)*j).sum(axis=0)-spin*curl)),
                     coulomb=self.w @ (p*(.5*vc+.75*vx)),
                     pairing=-self.g*(self.w @ (abs(d[:, PAIR])**2).sum(axis=0)))
        return fields, parts

    def matrices(self, fields, mu):
        out = []
        for field, chem in zip(fields, mu):
            f = field.copy()
            f[RHO] -= chem
            out.append([b.matrix(f*self.w) for b in self.blocks])
        return out
