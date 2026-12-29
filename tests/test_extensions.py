"""Small CPU checks for research components."""
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'LISE-Axial'))
from stages import pulse,Constrained
from signed import odd_density,odd_h,block,build,densities
from solver import initial
from axial import W0


class Extensions(unittest.TestCase):
    def test_table(self):
        g=Constrained(3,6,1.5)
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'v.npz'
            v=np.array([g.z,g.r])
            np.savez(p,time=[0.,1.],V=[v,3*v],r=g.r,z=g.z)
            fn=pulse(g,dict(table=p,steps=4,dt=.25))
            for t in (0.,.125,.5,1.):
                np.testing.assert_allclose(fn(t),(1+2*t)*v)

    def test_signed_adjoint(self):
        g=Constrained(3,6,1.5)
        rng=np.random.RandomState(8)
        for k in (-3,-1,0,2):
            b=block(g,k)
            x=rng.randn(b.size,b.size)
            x+=x.T
            v=rng.randn(4,len(g.w))
            np.testing.assert_allclose(np.sum(v*odd_density(g,k,x)),np.sum(x*odd_h(g,k,v)),atol=1.e-11)

    def test_particle_hole_spectrum(self):
        g=Constrained(3,6,1.5)
        f=initial(g)[0]
        odd=np.random.RandomState(1).randn(4,len(g.w))
        for w in (0,1,-1):
            h=build(g,f,odd,w,.13)
            for k,(_,a) in h.items():
                b=h[w-k-1][1]
                np.testing.assert_allclose(np.linalg.eigvalsh(a),-np.linalg.eigvalsh(b)[::-1],atol=1e-10)


if __name__=='__main__':
    unittest.main()
