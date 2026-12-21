"""033 只用人工生成的小矩阵，先验收再锁定。"""
import inspect
import itertools
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from freeze033 import OUT,ROOT,check,confirm,plans33,structure,scripts
from score033 import corrected,statistics,observed,candidate,direct
from predict033 import select,predict,checkpoint
from reference033 import prepare,complement,explicit,global_scores,reference
from metrics033 import decide,summary,inner,risk,stats,off_terms,loss_pair,analyze


class Tests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(33)
        self.x = self.rng.normal(size=(4,253,5))
        self.y = self.rng.normal(size=(8,253,5))
        _,self.p,self.t,_ = next(plans33(8,253))
        self.row = np.r_[0,self.p,self.t[:,:5].ravel()]

    def test_physical(self):
        y,p,t = self.y,self.p,self.t
        self.assertEqual(structure(p,t[:,:5],8),[500,500,200,800,759,0,0])
        sets = []
        for m,r in [(250,2),(100,5)]:
            x,obs = select(self.x,y,p,t,m,r)
            self.assertTrue(np.array_equal(obs,np.stack([y[t[j,:r],j] for j in p[:m]])))
            self.assertFalse(np.array_equal(obs,y[t[:m,:r],p[:m,None]]))
            sets.append({(j,a) for j in p[:m] for a in t[j,:r]})
            self.assertEqual(len(sets[-1]),500)
        a,b = sets
        h = {(j,a) for j in range(253) for a in t[j,5:]}
        self.assertEqual((len(a&b),len(a|b),len((a|b)&h)),(200,800,0))
        with self.assertRaises(ValueError):
            structure(p*0,t[:,:5],8)
        with self.assertRaises(ValueError):
            structure(p,t[:,:5]*0,8)

    def test_isolation(self):
        self.assertEqual(list(inspect.signature(candidate).parameters),["x","y","R"])
        v,meta = predict(self.x,self.y,self.row,(self.p,self.t))
        for j,(m,r) in enumerate([(250,2),(100,5)]):
            y = self.y+10
            a = self.p[:m]
            y[self.t[a,:r],a[:,None]] = self.y[self.t[a,:r],a[:,None]]
            changed,_ = predict(self.x,y,self.row)
            np.testing.assert_array_equal(v[j],changed[j])
            x,obs = select(self.x,self.y,self.p,self.t,m,r)
            np.testing.assert_allclose(v[j],direct(x,obs,[1/r,1/r-1/8]),atol=1e-12)
            self.assertLessEqual(meta["items"][j]["audit"],1e-11)

    def test_complement(self):
        for y in [self.y,np.repeat(self.y[:1],8,axis=0)]:
            first = self.t[:,:5]
            raw = explicit(y,first)
            for x,z in zip(observed(raw),complement(prepare(y),first)):
                np.testing.assert_allclose(x,z,atol=1e-12)
            v,meta = reference(self.x,y,prepare(y),self.row,(self.p,self.t))
            self.assertLessEqual(meta["audit"],1e-11)
            full,_ = global_scores(self.x,y)
            np.testing.assert_allclose(full,direct(self.x,y.transpose(1,0,2),[1/8,0]),atol=1e-12)
            if (y[0]==y[-1]).all():
                np.testing.assert_allclose(v,full[0],atol=1e-12)

    def test_invalid(self):
        a = np.ones((1,3))
        t,meta = corrected((a,a[0],a,np.array([1.75,2.,0.])),.5)
        self.assertEqual(meta,dict(floor=2,nonpos=1,clip=[2]))
        np.testing.assert_array_equal(t,a)
        for x,z,h in [(self.x*0,self.y[0],self.y[0]**2),(self.x,self.y[0]*0,self.y[0]**2),
                      (self.x,self.y[0],-self.y[0]**2),(self.x,self.y[0]*np.nan,self.y[0]**2)]:
            with self.assertRaises(ValueError):
                statistics(x,z,h)

    def test_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            a = (Path(d),"test",dict(bank="toy"),self.row[None],(1,2,2,4,5))
            with self.assertRaises(ValueError):
                checkpoint(*a)
            checkpoint(*a,lambda row:predict(self.x,self.y,row))
            checkpoint(*a)
            with self.assertRaises(ValueError):
                checkpoint(a[0],a[1],dict(bank="toy",drift=True),*a[3:])
            next(Path(d).glob("*.npy")).write_bytes(b"x")
            with self.assertRaises(ValueError):
                checkpoint(*a)

    def test_queries(self):
        a,b,h,g = self.rng.normal(size=(4,5))
        for k in range(1,6):
            ids = np.array(list(itertools.combinations(range(5),k)))
            def loss(x,y):
                return np.mean((x[ids].mean(1)-y[ids].mean(1))**2)
            e = a-h
            self.assertAlmostEqual(loss(a,h),risk(e.mean(),np.mean(e*e),k,5))
            self.assertAlmostEqual(loss(a,g)-loss(b,g)-loss(a,h)+loss(b,h),-2*inner(a-b,g-h,k))
            np.testing.assert_allclose(inner(np.stack([e,-e]),np.stack([e,-e]),k).mean(),loss(a,h))
            self.assertGreater(loss(a,h),0)

    def test_off(self):
        a,b,h = self.rng.normal(size=(3,7,4,5))
        for k in range(1,6):
            same = loss_pair((a,b),h,k)
            diff,center = off_terms((a,b),h,(a-b).mean(0),h.mean(0),7,k)
            brute = [loss_pair((a[i],b[i]),h[j],k) for i,j in itertools.permutations(range(7),2)]
            np.testing.assert_allclose(diff.mean(0),np.mean(brute,0),atol=1e-14)
            np.testing.assert_allclose((same-diff).mean(0),-2*center.sum(0)/6,atol=1e-14)

    def test_gate(self):
        self.assertEqual(decide(-2,-1),"A")
        self.assertEqual(decide(1,2),"B")
        for ends in ((0,1),(-1,0),(-1,1)):
            self.assertEqual(decide(*ends),"insufficient")
        self.assertEqual(decide(1,2,False),"incomplete")
        x = np.arange(7.)
        self.assertAlmostEqual(stats(x)["mcse"],np.std(x,ddof=1)/np.sqrt(7))
        self.assertEqual(summary(x,x*0)["reduction"],"NA")
        with self.assertRaises(ValueError):
            analyze("toy",[])


if __name__=="__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Tests)
    passed = [t._testMethodName for t in suite]
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise SystemExit(1)
    OUT.mkdir(exist_ok=True)
    history = subprocess.check_output([sys.executable,"-B",ROOT/"tools/history033.py"],cwd=ROOT).replace(b"\r\n",b"\n")
    path = OUT/"history.txt"
    if not path.exists():
        with path.open("xb") as f:
            f.write(history)
    check(path.read_bytes()==history,"appendix drift")
    confirm(OUT/"tests.json",dict(passed=passed,scripts=scripts()))
