import sys,json,unittest
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'LISE-Axial'))
from axial import Axial
from offaxis import AngularTD
from stages import stage3

class Joint(unittest.TestCase):
    def test_modes(self):
        g=Axial(2,6,2.5)
        a=AngularTD(g,32,cutoff=(1.2,1))
        self.assertLess(a.overlap_error,1.e-8)
        for m,alpha,k in a.modes:
            self.assertLessEqual(abs(m),1)
            self.assertLessEqual(np.hypot(alpha/g.radius,k*np.pi/g.length),1.2)
            self.assertIn((-m,alpha,k),a.modes)
    def test_proton(self):
        c=json.loads((root/'LISE-TESTS/stages/s3-F17.json').read_text())
        g=Axial(c['nr'],c['nz'],c['dr'],(8,9))
        r=stage3(g,c,None)
        self.assertAlmostEqual(r['exact']['Jz'],2.5)
        self.assertAlmostEqual(r['efa']['Jz'],0.)
        np.testing.assert_allclose(r['exact']['NZ'],[8,9],atol=1e-7)

if __name__=='__main__':unittest.main()
