"""Small checks independent of the GPU and any archived trajectories."""
import json,sys,unittest
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from space_report import common_grid,KEYS

class CommonGridTest(unittest.TestCase):
    def test_cards(self):
        for a,n in KEYS:
            card=json.loads((ROOT/'LISE-TESTS/impact/space'/f'O{a}-r{n}.json').read_text())
            self.assertEqual((card['nr'],card['nz'],card['N'],card['Z']),(n,2*n,a-8,8))
            self.assertEqual((2*n*card['dr'],4*n*card['dz'],card['steps']*card['dt']),(15.,30.,240.))

    def test_density(self):
        for n in (6,8,10,12):
            project,weights=common_grid(n)
            r=3.75*(1+np.polynomial.legendre.leggauss(3*n+6)[0])
            z=30*np.arange(4*n+1)/(8*n+1)
            def model(r,z):
                return (1-(r[:,None]/7.5)**2)*(1+.5*np.cos((2*np.pi*4*n/30)*z))
            rho=model(r,z).ravel()
            density=project(dict(r=np.repeat(r,len(z)),z=np.tile(z,len(r)),rho=np.stack([.4*rho,.6*rho])))
            rr=np.r_[0.,3.75*(1+np.polynomial.legendre.leggauss(84)[0])]
            np.testing.assert_allclose(density,model(rr,30*np.arange(97)/193),rtol=0,atol=1.e-12)
            self.assertAlmostEqual(np.sum(density[1:]*weights),np.pi*7.5**2*15,places=9)

if __name__=='__main__':unittest.main()
