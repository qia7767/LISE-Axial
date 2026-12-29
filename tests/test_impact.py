"""Regression for head-on reflection, restart and time stepping, CPU only."""
import sys
import unittest
from pathlib import Path
import numpy as np
from tempfile import TemporaryDirectory
import json
import subprocess

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'LISE-Axial'))
from impact import read,load,reflect,step,diagnostic
from stages import incoming
from axial import Axial
from run import save_state


def diff(a,b):
    return max(np.max(abs(x-y)) for sp,sq in zip(a,b) for x,y in zip(sp,sq))


class Impact(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.card=dict(nr=3,nz=6,dr=1.6,dz=1.6,N=12,Z=8,regulator='legacy',
                      wave_number=.2,pair_phase=[0.,0.],steps=4,dt=.1)
        cls.small=Axial(3,6,1.6)
        cls.g,cls.s,cls.mu,_=incoming(cls.small,cls.card)

    def test_fold(self):
        a,y,restore=reflect(self.g,self.s)
        self.assertLess(diff(self.s,restore(y)),1e-10)
        for method in ('midpoint','rk4'):
            whole=step(self.g,self.s,self.mu,.1,method)
            half=step(a,y,self.mu,.1,method)
            self.assertLess(diff(whole,restore(half)),1e-10)
            np.testing.assert_allclose(diagnostic(self.g,whole,.1,False,np.asarray),
                                       diagnostic(a,half,.1,True,np.asarray),atol=1e-9)

    def test_phase(self):
        g,x,_,_=incoming(self.small,dict(self.card,pair_phase=[np.pi,0]))
        with self.assertRaises(ValueError):reflect(g,x)

    def test_order(self):
        g,y,_=reflect(self.g,self.s)
        def evolve(n):
            x=y
            for _ in range(n):x=step(g,x,self.mu,.4/n,'rk4')
            return x
        a,b,c=[evolve(n) for n in (2,4,8)]
        ratio=diff(a,b)/diff(b,c)
        print('RK4 step-halving ratio',ratio)
        self.assertTrue(13<ratio<19)

    def test_checkpoint(self):
        with TemporaryDirectory() as d:
            p=Path(d)
            (p/'seed.json').write_text(json.dumps(dict(card=self.card)))
            save_state(p/'seed.npz',self.g,self.s,self.mu)
            def run(name,n,*extra):
                subprocess.run([sys.executable,'-B',str(root/'LISE-Axial/impact.py'),str(p),
                    str(p/name),'--steps',str(n),'--stride','1',*extra],check=True,stdout=subprocess.DEVNULL)
                return p/name/'checkpoint.npz'
            ref=run('whole',4)
            half=run('half',2)
            result=run('part',2,'--restart',str(half))
            self.assertLess(diff(load(self.g,ref)[0],load(self.g,result)[0]),1e-13)
            self.assertAlmostEqual(np.loadtxt(p/'part/trace.dat')[-1,0],.4)


if __name__=='__main__':unittest.main()
