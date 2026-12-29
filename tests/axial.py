"""Independent checks for the RZ basis, variational derivatives and evolution."""
import sys
from pathlib import Path
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'LISE-Axial'))
from axial import Axial, B, sandwich, RHO, PAIR
from solver import scf, kick, evolve
from run import DEFAULT, read_input


class AxialTest(unittest.TestCase):
    def test_cards(self):
        folder = ROOT/'LISE-TESTS/O20/Axial'
        for name in ('gpv','is2','static'):
            p = read_input(folder/(name+'.in'))
            self.assertEqual(p['nr'],12 if name=='static' else 4)
            self.assertEqual(p['dr'],p['dz'])
            self.assertEqual(p['nx'],24 if name=='static' else 8)
            self.assertEqual(p['nx'],p['nz'])
            self.assertEqual(p['dx'],.75 if name=='static' else 1.25)
        p = read_input(folder/'long.in')
        self.assertEqual((p['nr'],p['dr'],p['nz'],p['dz']),(4,1.25,14,1.0))
        g = Axial(p['nr'],p['nz'],p['dr'],dz=p['dz'],regulator=p['regulator'])
        self.assertEqual((g.radius,g.length),(5.,14.))
        self.assertAlmostEqual(g.w.sum(),350*np.pi,places=9)

    def test_density_modes(self):
        from moments import moments
        g = Axial(3,6,10/6)
        seed, mu, _ = scf(g)
        rho = g.densities(seed)[0][:,RHO].real
        m = moments(g,rho)
        self.assertAlmostEqual(m[6], (g.w*rho.sum(axis=0)) @ (2*g.z**2-g.r**2),places=9)
        self.assertAlmostEqual(m[7],0.,places=9)
        for mode in ('is0','is2','is3'):
            back = kick(g,kick(g,seed,.001,mode),-.001,mode)
            for sp,original in zip(back,seed):
                for a,b in zip(sp,original):
                    np.testing.assert_allclose(a,b,atol=1.e-12)
            _,p = evolve(g,seed,mu,.0001,2,.008,mode)
            _,n = evolve(g,seed,mu,-.0001,2,.008,mode)
            np.testing.assert_allclose(p[:,2:4],np.tile([12,8],(3,1)),atol=1.e-8,rtol=0)
            self.assertGreater(abs(p[-1,4]-n[-1,4]),1.e-9)

    def test_basis(self):
        g = Axial(4, 8, 1.25)
        self.assertAlmostEqual(g.w.sum(), np.pi*g.radius**2*g.length, places=10)
        for block in g.blocks:
            for s, f, fr, fz, az in block.comp:
                identity = np.eye(f.shape[1])
                np.testing.assert_allclose(sandwich(f, g.w, f), identity, atol=1.e-12)
                direct = (sandwich(fr, g.w, fr)+sandwich(fz, g.w, fz)
                          +sandwich(f, g.w*az**2, f))
                np.testing.assert_allclose(B*direct, np.diag(block.t[s]), atol=1.e-10)

    def test_gpv_smoothing(self):
        from solver import gpv_matrices, gpv_moment
        g = Axial(3, 6, 10/6, regulator='cylinder')
        seed, mu, _ = scf(g)
        m = gpv_matrices(g, 60.)
        for h in m:
            np.testing.assert_allclose(h, h.T, atol=1.e-13)
        plus = kick(g, seed, 1.e-4, matrices=m)
        back = kick(g, plus, -1.e-4, matrices=m)
        for x,y in zip(seed[0],back[0]):
            np.testing.assert_allclose(x,y,atol=1.e-13)
        _, local = evolve(g,seed,mu,1.e-4,3,.01)
        _, limit = evolve(g,seed,mu,1.e-4,3,.01,gpv_scale=1.e20)
        np.testing.assert_allclose(limit,local,rtol=0.,atol=2.e-11)
        _, sm = evolve(g,seed,mu,1.e-4,3,.01,gpv_scale=60.)
        self.assertLess(sm[0,7],0.)
        self.assertLess(abs(sm[0,7]),abs(local[0,7]))
        self.assertAlmostEqual(sm[0,7],-2*gpv_moment(m,plus).imag,places=12)
        with self.assertRaises(ValueError):
            evolve(g,seed,mu,0.,1,.01,gpv_scale=-1.)

    def test_variation(self):
        # Random complex density variations exercise all fields, including time-odd.
        g = Axial(2, 4, 1.25)
        rng = np.random.RandomState(127)
        def random_matrix(k):
            return (rng.randn(k, k)+1j*rng.randn(k, k))*.01
        def variation(k):
            a, b = random_matrix(k), random_matrix(k)
            a, b = a+a.conj().T, b+b.T
            return np.block([[a, b], [b.conj(), -a.conj()]])
        def random_blocks():
            return [[variation(b.size) for b in g.blocks] for _ in range(2)]
        x, dx = random_blocks(), random_blocks()
        for sp in x:
            for a in sp:
                a += .5*np.eye(len(a))
        f, _ = g.functional(*g.densities(x))
        exact = 0.
        for hs, ys in zip(g.matrices(f, (0, 0)), dx):
            for h, y in zip(hs, ys):
                np.testing.assert_allclose(h, h.conj().T, atol=1.e-13)
                exact += np.vdot(h, y).real
        def energy(eps):
            state = [[a+eps*b for a, b in zip(s, ds)] for s, ds in zip(x, dx)]
            return sum(g.functional(*g.densities(state))[1].values())
        eps = 1.e-4
        numerical = (energy(eps)-energy(-eps))/(2*eps)
        self.assertAlmostEqual(numerical, exact, delta=1.e-7)

    def test_o20(self):
        params = read_input(DEFAULT)
        g = Axial(params['nx']//2, params['nz'], params['dx'], (params['N'], params['Z']))
        states, mu, log = scf(g)
        self.assertLess(log[-1, -1], 1.e-7)
        self.assertAlmostEqual(log[-1, 1], -138.14712925, delta=1.e-5)
        d, kinetic = g.densities(states)
        np.testing.assert_allclose(d[:, RHO] @ g.w, [12, 8], atol=1.e-8, rtol=0.)
        self.assertGreater(abs(d[0, PAIR] @ g.w), 1.)
        h = g.matrices(g.functional(d, kinetic)[0], mu)
        for hs, sp in zip(h, states):
            for a, x in zip(hs, sp):
                np.testing.assert_allclose(a @ x, x @ a, atol=1.e-7)
                np.testing.assert_allclose(np.linalg.eigvalsh(a),
                                           -np.linalg.eigvalsh(a)[::-1], atol=2.e-12)
        back = kick(g, kick(g, states, .13), -.13)
        for u, v in zip(back[0], states[0]):
            np.testing.assert_allclose(u, v, atol=1.e-13)
        # Same final time with dt, dt/2 and dt/4. Midpoint error should drop fourfold.
        endpoints = []
        for factor in (1, 2, 4):
            final, rows = evolve(g, states, mu, 1.e-4, factor, .04/factor)
            endpoints.append(rows[-1, 6:8])
            self.assertLess(abs(rows[-1, 8]-rows[0, 8]), 1.e-7)
            for sp in final:
                for x in sp:
                    np.testing.assert_allclose(x @ x, x, atol=1.e-12)
        a, b = np.linalg.norm(np.diff(endpoints, axis=0), axis=1)
        self.assertTrue(3.7 < a/b < 4.3, a/b)
        print('GPV timestep difference ratio', a/b)


if __name__ == '__main__':
    unittest.main()
