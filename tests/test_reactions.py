"""Coupled angular TDHFB and fragment identification regression suite."""
import sys,json,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'LISE-Axial'))
from offaxis import prepare
from impact import step
from fragments import classify,periodic_labels,candidates,analyze

class AngularTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        c=json.loads((ROOT/'LISE-TESTS/impact/offaxis/O20.json').read_text())
        cls.lab,cls.x,cls.mu,cls.blocks=prepare(c)

    def test_axial_limit(self):
        lab,g=self.lab,self.lab.grid
        h=g.matrices(g.functional(*g.densities(self.blocks))[0],self.mu)
        np.testing.assert_allclose(lab.matrices(lab.fields(self.x)[2],self.mu),
                                   np.stack([lab.lift(sp) for sp in h]),rtol=0,atol=1.e-9)
        ref=step(g,self.blocks,self.mu,.2,'rk4')
        diff=np.max(abs(lab.step(self.x,self.mu,.2)-np.stack([lab.lift(sp) for sp in ref])))
        self.assertLess(diff,1.e-10)
        print('b=0 axial/azimuthal max difference',diff)

    def test_mirror_and_variation(self):
        lab=self.lab
        pos,_=lab.displace(self.x,1.)
        neg,_=lab.displace(self.x,-1.)
        s=lab.step(pos,self.mu,.2)
        mirror=lab.step(neg,self.mu,.2)
        np.testing.assert_allclose(lab.record(s,.2)[0]*np.array([1,1,1,1,-1,1,-1,1,-1,-1,-1,-1,1]),
                                   lab.record(mirror,.2)[0],atol=1.e-9,rtol=0)
        # A tangent to the particle-hole symmetric generalized projector.
        rng=np.random.RandomState(7)
        k=rng.normal(size=s.shape)+1j*rng.normal(size=s.shape)
        k=(k+k.conj().transpose(0,2,1))/100
        n=2*lab.n
        for x in k:
            x[n:,n:]=-lab.reverse(x[:n,:n])
            a=x[:n,n:]
            x[:n,n:]=.5*(a+lab.reverse(a.conj().T))
            x[n:,:n]=x[:n,n:].conj().T
        for x in s:
            np.testing.assert_allclose(lab.reverse(x[:n,:n])+x[n:,n:],np.eye(n),atol=1.e-10,rtol=0)
        delta=1j*(k@s-s@k)
        h=lab.matrices(lab.fields(s)[2],[0.,0.])
        eps=1.e-4
        numeric=(lab.fields(s+delta*eps)[0]-lab.fields(s-delta*eps)[0])/(2*eps)
        err=abs(numeric-.5*np.vdot(h,delta).real)
        self.assertLess(err,1.e-6)
        print('variation error',err)

class FragmentTest(unittest.TestCase):
    def test_seam(self):
        m=np.zeros((10,5,7),bool)
        m[[0,-1],2,2]=True
        m[4,3,3]=True
        tags=periodic_labels(m)
        self.assertEqual(tags[0,2,2],tags[-1,2,2])
        self.assertNotEqual(tags[0,2,2],tags[4,3,3])

    def mock(self,d,t):
        z=np.linspace(-15,15,121)
        w=np.full((1,1,len(z)),6.)
        xyz=np.zeros((*w.shape,3))
        xyz[0,0,:,2]=z
        profile=sum(.08*np.exp(-((z-q)/1.5)**2) for q in (d,-d))
        rho=np.stack([profile,profile]).reshape(2,1,1,-1)
        result=candidates((rho,w,xyz,15-abs(xyz[...,2])),.03,2.,2.)
        self.assertAlmostEqual(sum(result['unassigned_NZ'])+sum(x['A'] for x in result['objects']),(rho*w).sum())
        return dict(time=t,**result)

    def test_approach_and_separation(self):
        f=[self.mock(d,t) for t,d in enumerate([9,8,7,6,0,5,6,7])]
        self.assertEqual(classify(f[:4])['status'],'approaching')
        self.assertEqual(classify(f[:5])['status'],'connected')
        self.assertEqual(classify(f[:7])['status'],'undetermined')
        f[-1]['objects'].reverse()
        self.assertEqual(len(classify(f)['accepted']),2)
        self.assertEqual(classify(f,margin=10)['status'],'near_wall')
        f[-1]['objects'][0]['A']+=1
        self.assertEqual(classify(f)['status'],'changing_mass')

    def test_archived(self):
        for name in ('run16','run20','pi'):
            report=analyze(ROOT/'validation/impact'/name)
            self.assertEqual(report['status'],'connected')
            for test in report['tests']:
                self.assertEqual(test['frames'][0]['count'],2)
                self.assertFalse(test['accepted'])

    def test_continued_collision(self):
        d=ROOT/'validation/fragments'
        for a,expected in [('O16','outgoing_candidates'),('O20','threshold_sensitive')]:
            r=analyze(d/a,continuations=[d/(a+'-ext')])
            self.assertEqual(r['status'],expected)
            self.assertEqual(len(r['tests'][0]['frames']),56)
            self.assertEqual(len(r['accepted']),2 if a=='O16' else 0)
            if a=='O16':
                left,right=r['accepted']
                self.assertLess(left['velocity_c'][2],0)
                self.assertAlmostEqual(left['velocity_c'][2],-right['velocity_c'][2])
                self.assertAlmostEqual(left['A'],right['A'])
        with self.assertRaises(ValueError):
            analyze(d/'O16',continuations=[d/'O20-ext'])

if __name__=='__main__':unittest.main()
