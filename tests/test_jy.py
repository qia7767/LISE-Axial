"""Check the optional tangent constraint without using a saved trajectory."""
import sys,json,unittest
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'LISE-Axial'))
from offaxis import prepare

class Jy(unittest.TestCase):
    def test_tangent(self):
        for name in ['O16','O20']:
            c=json.loads((root/'LISE-TESTS/impact/jy'/(name+'.json')).read_text())
            lab,x,mu,_=prepare(c)
            s,_=lab.displace(x,1.)
            h=lab.matrices(lab.fields(s)[2],mu)
            a=lab.conserve_jy(h,s)
            np.testing.assert_allclose(a,a.conj().transpose(0,2,1),atol=1e-10)
            ds=-1j*(a@s-s@a)
            n=2*lab.n
            self.assertLess(abs(np.vdot(h,ds).real),1e-7)
            self.assertLess(abs(sum(np.vdot(lab.jy,v[:n,:n]) for v in ds)),1e-8)
            for v in ds:
                self.assertLess(abs(np.trace(v[:n,:n])),1e-8)
                np.testing.assert_allclose(lab.reverse(v[:n,:n]),-v[n:,n:],atol=1.e-9)
            self.assertGreater(np.max(abs(h-a)),1e-5)

if __name__=='__main__':unittest.main()
