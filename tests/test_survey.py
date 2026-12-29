import unittest,sys,json
import numpy as np
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'LISE-Axial'))
from signed import occupy,solve
from spherical import incoming_joint
from axial import Axial

class Survey(unittest.TestCase):
    def test_crossing(self):
        # Two independent levels. The previously blocked orbital is now higher.
        mats={k:(2,np.diag([2.,1.,-2.,-1.])) for k in (0,-1)}
        for mode in ('exact','efa'):
            save=[]
            _,s=occupy(mats,1,0.,mode,0,0.,0.,np.array([1.,0.,0.,0.]),save)
            self.assertEqual(save[1],1)
            self.assertAlmostEqual(sum(x[0,0] for n,x in s.values()),1.)
            self.assertAlmostEqual(sum(x[1,1] for n,x in s.values()),0.)
    def test_joint(self):
        card=json.loads((root/'LISE-TESTS/impact/selfconsistent/O20-small.json').read_text())
        lab,x,mu,meta=incoming_joint(card)
        self.assertLess(abs(x@x-x).max(),1e-8)
        np.testing.assert_allclose(lab.record(x,0)[0][[1,2,8]],[24,16,1],atol=1e-7)
    def test_double(self):
        g=Axial(3,6,5/3,(9,9))
        for mode in ('exact','efa'):
            a=solve(g,mode,config={0:1,1:1})
            self.assertAlmostEqual(a['Jz'],3 if mode=='exact' else 0)
            self.assertAlmostEqual(a['mixing_trace'],0 if mode=='exact' else 2)
if __name__=='__main__':unittest.main()
