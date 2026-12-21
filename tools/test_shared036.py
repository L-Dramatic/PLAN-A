"""036 只用人工生成的小矩阵，先验收再锁定。"""
import inspect
import itertools
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from freeze036 import OUT,ROOT,CONFIG,check,confirm,plans36,structure,scripts
from score036 import corrected,statistics,observed,candidate,direct
from predict036 import select,predict,checkpoint
from reference036 import prepare,complement,explicit,reference
from metrics036 import analyze,compare,direction,verdict,relative
from score036 import reduce_scores,calibrate,lookup
from model036 import gain,kernel,scale_score
from audit036 import angle,independent


class Tests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(36)
        self.x = self.rng.normal(size=(4,253,5))
        self.y = self.rng.normal(size=(8,253,5))
        _,self.p,self.t,_ = next(plans36(8,253))
        self.row = np.r_[0,self.p,self.t[:,:5].ravel()]

    def test_physical(self):
        y,p,t = self.y,self.p,self.t
        self.assertEqual(structure(p,t[:,:5],8)[:6],[80,120,200,300,320,480])
        sets = []
        for m,r in CONFIG.values():
            x,obs = select(self.x,y,p,t,m,r)
            self.assertTrue(np.array_equal(obs,np.stack([y[t[j,:r],j] for j in p[:m]])))
            self.assertFalse(np.array_equal(obs,y[t[:m,:r],p[:m,None]]))
            sets.append({(j,a) for j in p[:m] for a in t[j,:r]})
            self.assertEqual(len(sets[-1]),m*r)
        self.assertTrue(sets[0]<sets[1])
        self.assertEqual(len(sets[2]),200)
        for (i,(m,r)),(j,(p0,s)) in itertools.combinations(enumerate(CONFIG.values()),2):
            self.assertEqual(len(sets[i]&sets[j]),min(m,p0)*min(r,s))
        h = {(j,a) for j in range(253) for a in t[j,5:]}
        self.assertEqual((len(set.union(*sets)),len(set.union(*sets)&h)),(480,0))
        with self.assertRaises(ValueError):
            structure(p*0,t[:,:5],8)
        with self.assertRaises(ValueError):
            structure(p,t[:,:5]*0,8)

    def test_isolation(self):
        self.assertEqual(list(inspect.signature(candidate).parameters),["x","y"])
        v,meta = predict(self.x,self.y,self.row,(self.p,self.t))
        for j,(m,r) in enumerate(CONFIG.values()):
            y = self.y+10
            a = self.p[:m]
            y[self.t[a,:r],a[:,None]] = self.y[self.t[a,:r],a[:,None]]
            changed,_ = predict(self.x,y,self.row)
            np.testing.assert_array_equal(v[j],changed[j])
            x,obs = select(self.x,self.y,self.p,self.t,m,r)
            np.testing.assert_allclose(v[j],reduce_scores(direct(x,obs)[0],m,r,4)[0],atol=1e-12)
            self.assertLessEqual(meta["items"][j]["audit"],1e-11)

    def test_complement(self):
        for y in [self.y,np.repeat(self.y[:1],8,axis=0)]:
            first = self.t[:,:5]
            raw = explicit(y,first)
            for x,z in zip(observed(raw),complement(prepare(y),first)):
                np.testing.assert_allclose(x,z,atol=1e-12)
            v,meta = reference(self.x,y,prepare(y),self.row,(self.p,self.t))
            self.assertLessEqual(meta["audit"],1e-11)
            np.testing.assert_allclose(v,direct(self.x,raw,False)[0],atol=1e-12)
        y = self.y.copy()
        for j,t in enumerate(self.t):
            y[t[5:],j] = self.rng.normal(size=(3,5))
        self.assertFalse(np.array_equal(reference(self.x,y,prepare(y),self.row)[0],
                                        reference(self.x,self.y,prepare(self.y),self.row)[0]))
        np.testing.assert_array_equal(predict(self.x,y,self.row)[0],predict(self.x,self.y,self.row)[0])

    def test_invalid(self):
        a = np.ones((1,4))
        t,meta,f = corrected((a,a[0],a,np.array([1.5,2.,3.,0.])),2)
        self.assertEqual(meta,dict(floor=2,nonpos=2,clip=[3]))
        np.testing.assert_array_equal(t,a)
        np.testing.assert_array_equal(f,[False,True,True,False])
        for x,z,h in [(self.x*0,self.y[0],self.y[0]**2),(self.x,self.y[0]*0,self.y[0]**2),
                      (self.x,self.y[0],-self.y[0]**2),(self.x,self.y[0]*np.nan,self.y[0]**2)]:
            with self.assertRaises(ValueError):
                statistics(x,z,h)

    def test_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            a = (Path(d),"test",dict(bank="toy"),self.row[None],(1,6,7,4))
            with self.assertRaises(ValueError):
                checkpoint(*a)
            checkpoint(*a,lambda row:predict(self.x,self.y,row))
            checkpoint(*a)
            with self.assertRaises(ValueError):
                checkpoint(a[0],a[1],dict(bank="toy",drift=True),*a[3:])
            next(Path(d).glob("*.npy")).write_bytes(b"x")
            with self.assertRaises(ValueError):
                checkpoint(*a)

    def test_gain(self):
        for m,r in CONFIG.values():
            for v in (1.,1.9,2.,2.25):
                self.assertLess(abs(kernel(v,m-1)-angle(v,m-1)),1e-9)
            self.assertLess(abs(gain(m,r,.6)-independent(m,r,.6,2)[1]),1e-9)
        with self.assertRaises(ValueError):
            gain(40,2,1.)

    def test_fallback(self):
        t = np.array([-1.,0.,1.])
        for j,reason in [(0,"zero"),(2000,"one"),(1999,"invalid_c")]:
            v,info = calibrate(t,40,2,j,2000)
            self.assertEqual(info["fallback"],reason)
            np.testing.assert_array_equal(t,v)
        v,info = calibrate(t,40,2,620,2000)
        self.assertEqual(info["mean_clip"],[1,0,1])
        np.testing.assert_array_equal(v,[scale_score(x,40,2,620) for x in t])
        with self.assertRaises(ValueError):
            lookup(40,2,-1,2000)

    def test_direction(self):
        v = np.ones((8,4))
        ids = np.arange(8)
        for a,b,label in [(-1,1,"confirm"),(1,1,"refute"),(-1,-1,"refute"),(0,1,"insufficient"),
                          (-1,0,"insufficient"),(0,0,"insufficient")]:
            d = direction(a*v,b*v,ids)
            self.assertEqual(d["verdict"],label)
            self.assertEqual(d["diff_mean"],b-a)
        self.assertEqual(verdict(None,{}),"incomplete")
        v[:,2:] = -1
        self.assertEqual(direction(v,v,ids)["first_mean"],0)
        self.assertEqual(compare(v,v*0,v*0,ids)["delta"],1)
        self.assertEqual(compare(v,v,v*0,ids)["verdict"],"unchanged")
        self.assertEqual(relative(v,v),("NA","NA"))
        with self.assertRaises(ValueError):
            analyze("toy","P",[],{})

    def test_degenerate(self):
        for m,r in CONFIG.values():
            with self.assertRaises(ValueError):
                candidate(self.x[:,:m],np.ones((m,r,5)))
            with self.assertRaises(ValueError):
                candidate(self.x[:,:m]*0,self.y[:r,:m].transpose(1,0,2))


if __name__=="__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Tests)
    passed = [t._testMethodName for t in suite]
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise SystemExit(1)
    OUT.mkdir(exist_ok=True)
    history = subprocess.check_output([sys.executable,"-B",ROOT/"tools/history036.py"],cwd=ROOT).replace(b"\r\n",b"\n")
    path = OUT/"history.txt"
    if not path.exists():
        with path.open("xb") as f:
            f.write(history)
    check(path.read_bytes()==history,"appendix drift")
    confirm(OUT/"tests.json",dict(passed=passed,scripts=scripts()))
