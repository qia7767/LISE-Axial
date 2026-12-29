"""Numerical normalization of the UV subtraction and periodic-boundary controls."""
import sys
from pathlib import Path
import unittest
import numpy as np
from scipy.integrate import quad, dblquad

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'LISE-Axial'))
from axial import Axial, coupling, B, sandwich
from solver import initial, fill


class Controls(unittest.TestCase):
    def test_unequal_cutoffs(self):
        for dr,dz in [(1.25,1.),(.75,1.25)]:
            a = dr/dz
            end = quad(lambda r: a*r/(a*a+r*r),0,1)[0]
            side = quad(lambda z: 1/(1+z*z),0,a)[0]
            factor = (1/coupling(dr,'cylinder',dz)-1/230.)*4*np.pi*B*dr
            self.assertAlmostEqual(factor,end+side,places=12)
            with self.assertRaises(ValueError):
                coupling(dr,'legacy',dz)

    def test_uv(self):
        # Surface integral of k/k^2 (divergence 1/k^2). Distances in pi/h.
        side = dblquad(lambda y,x: 1/(1+x*x+y*y), -1, 1, lambda _: -1, lambda _: 1)[0]
        cube = 6*side/(4*np.pi)
        end = quad(lambda r: 2*np.pi*r/(1+r*r), 0, 1)[0]
        barrel = quad(lambda z: 2*np.pi/(1+z*z), -1, 1)[0]
        cylinder = (2*end+barrel)/(4*np.pi)
        print('cube %.10f cylinder %.10f' % (cube,cylinder))
        for name, expected, tol in [('legacy',cube,1.e-6), ('cylinder',cylinder,1.e-12)]:
            for h in (.9375, 1.25, 1.5):
                factor = (1/coupling(h,name)-1/230.)*4*np.pi*B*h
                self.assertLess(abs(factor-expected),tol)

    def test_fourier(self):
        for bc in ('periodic','periodic-low','periodic-high'):
            g = Axial(4, 8, 1.25, boundary=bc)
            for block in g.blocks:
                for s, f, fr, fz, az in block.comp:
                    np.testing.assert_allclose(sandwich(f,g.w,f),np.eye(f.shape[1]),atol=1.e-12)
                    t = sandwich(fr,g.w,fr)+sandwich(fz,g.w,fz)+sandwich(f,g.w*az**2,f)
                    np.testing.assert_allclose(B*t,np.diag(block.t[s]),atol=1.e-10)

    def test_parity(self):
        g = Axial(4,8,1.25)
        h = g.matrices(initial(g), [0.,0.])[0]
        signature = [((np.arange(b.size)%2==0) ^ (np.arange(b.size)>=b.split))
                     for b in g.blocks]
        for asymmetric in (False, True):
            if asymmetric:
                h[0][0,1] = h[0][1,0] = .1
                k = len(h[0])//2
                h[0][k,k+1] = h[0][k+1,k] = -.1
            mu, a = fill(h,12,-5)
            mu2, b = fill(h,12,-5,signature)
            self.assertAlmostEqual(mu,mu2,places=10)
            for x,y in zip(a,b):
                np.testing.assert_allclose(x,y,atol=1.e-12)


if __name__ == '__main__':
    unittest.main()
