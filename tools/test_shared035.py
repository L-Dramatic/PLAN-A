"""035 只用人工生成的小矩阵，先验收再锁定。"""
import inspect
import itertools
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from freeze035 import OUT,ROOT,CONFIG,check,confirm,plans35,structure,scripts
from score035 import corrected,statistics,observed,candidate,direct
from predict035 import select,predict,checkpoint
from reference035 import prepare,complement,explicit,reference
from metrics035 import moment,terms,integrated,off,decision,contrast,full,analyze,mechanism,gaps,gap_losses,decompose


class Tests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(35)
        self.x = self.rng.normal(size=(4,253,5))
        self.y = self.rng.normal(size=(8,253,5))
        _,self.p,self.t,_ = next(plans35(8,253))
        self.row = np.r_[0,self.p,self.t[:,:5].ravel()]

    def test_physical(self):
        y,p,t = self.y,self.p,self.t
        self.assertEqual(structure(p,t[:,:5],8)[:5],[400,500,498,500,500])
        sets = []
        for m,r in CONFIG.values():
            x,obs = select(self.x,y,p,t,m,r)
            self.assertTrue(np.array_equal(obs,np.stack([y[t[j,:r],j] for j in p[:m]])))
            self.assertFalse(np.array_equal(obs,y[t[:m,:r],p[:m,None]]))
            sets.append({(j,a) for j in p[:m] for a in t[j,:r]})
            self.assertEqual(len(sets[-1]),m*r)
        self.assertTrue(sets[0]<sets[1])
        self.assertEqual(len(sets[2]),498)
        for (i,(m,r)),(j,(p0,s)) in itertools.combinations(enumerate(CONFIG.values()),2):
            self.assertEqual(len(sets[i]&sets[j]),min(m,p0)*min(r,s))
        h = {(j,a) for j in range(253) for a in t[j,5:]}
        self.assertEqual((len(set.union(*sets)),len(set.union(*sets)&h)),(891,0))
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
            np.testing.assert_allclose(v[j],direct(x,obs)[0],atol=1e-12)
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
            a = (Path(d),"test",dict(bank="toy"),self.row[None],(1,5,9,5))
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
        u,h,v,w = self.rng.normal(size=(4,5))
        f = np.array([1.,0.,1.,0.,0.])
        for k in range(1,6):
            ids = np.array(list(itertools.combinations(range(5),k)))
            def means(x):
                return x[ids].mean(1)
            for r in range(2,5):
                xs = [u,h,v,w][:r]
                self.assertAlmostEqual(moment(k,*xs),np.prod(list(map(means,xs)),axis=0).mean())
            vals = full(means(u),means(f),means(v))
            for name,l in integrated(terms(k,u,f,v,h)).items():
                self.assertAlmostEqual(l,np.mean((vals[name]-means(h))**2))

    def test_off(self):
        t,h,f = self.rng.uniform(size=(3,7,4))
        brute = [np.mean([((1-.1*f[j])*t[i]-h[i])**2 for j in range(7) if i!=j],0) for i in range(7)]
        np.testing.assert_allclose(off(t,h,f),brute,atol=1e-14)
        self.assertLess(mechanism(t,h,np.broadcast_to(f[:,:1],f.shape))["residual"],1e-14)

    def test_factors(self):
        for t in (-.7,.7):
            for f in [0.,.0495,.05,1.]:
                z = full(t,f,t)
                self.assertEqual(z["C"],(1-.1*f)*t)
                self.assertEqual(z["Step"],t if f<.05 else .99*t)
                if not f:
                    self.assertEqual(t,z["C"])

    def test_middle(self):
        for m,r in [(166,3),(125,4)]:
            _,obs = select(self.x,self.y,self.p,self.t,m,r)
            z,s = observed(obs)
            np.testing.assert_allclose(z,obs.mean(1))
            np.testing.assert_allclose(s,obs.var(1,ddof=1))
            with self.assertRaises(ValueError):
                candidate(self.x[:,:m-1],obs[:-1])

    def test_budget(self):
        d = {k:self.rng.uniform(size=(7,4)) for k in ("CA400","UA400","UA500","UB500")}
        self.assertLess(decompose(d),1e-14)
        self.assertEqual(contrast(d["CA400"],d["UB500"],np.arange(7))["n"],7)

    def test_gaps(self):
        t,v,h,y = self.rng.normal(size=(4,7,4))
        f = np.full_like(t,.2)
        raw,cal,fixed = gap_losses((t,h,f),(v,y,f))
        for loss,factor in [(raw,1.),(cal,.98),(fixed,.99)]:
            brute = [np.mean([(factor*(t[b,i]-v[b,j])-h[b,i]+y[b,j])**2
                             for i,j in itertools.product(range(4),repeat=2)]) for b in range(7)]
            np.testing.assert_allclose(loss,brute)
        x = np.zeros_like(t)
        data = {a:{c:(p,q,x) for c in CONFIG} for a,p,q in [("P",t,h),("S",v,y),("E",-t,h)]}
        rows = gaps("cifar10",data)
        self.assertEqual(len(rows),40)
        self.assertTrue(all(r["n"]==7 for r in rows))
        self.assertTrue(all(r["verdict"]=="unchanged" for r in rows if r["right"]=="U"))
        del data["E"]
        self.assertTrue(all(r["pair"]=="P-S" for r in gaps("cifar10",data)))

    def test_gate(self):
        self.assertEqual(decision(-2,-1,False),"improve")
        self.assertEqual(decision(1,2,False),"harm")
        self.assertEqual(decision(0,0,True),"unchanged")
        for ends in ((0,1),(-1,0),(-1,1)):
            self.assertEqual(decision(*ends,False),"insufficient")
        x = np.arange(7.)
        errors = np.stack([x,-x],axis=1)
        r = contrast(errors**2,errors*0,np.arange(7))
        self.assertAlmostEqual(r["mcse"],np.std(x*x,ddof=1)/np.sqrt(7))
        self.assertEqual(r["delta"],(x*x).mean())
        self.assertEqual(r["reduction"],"NA")
        with self.assertRaises(ValueError):
            analyze("toy","P",[])


if __name__=="__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Tests)
    passed = [t._testMethodName for t in suite]
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise SystemExit(1)
    OUT.mkdir(exist_ok=True)
    history = subprocess.check_output([sys.executable,"-B",ROOT/"tools/history035.py"],cwd=ROOT).replace(b"\r\n",b"\n")
    path = OUT/"history.txt"
    if not path.exists():
        with path.open("xb") as f:
            f.write(history)
    check(path.read_bytes()==history,"appendix drift")
    confirm(OUT/"tests.json",dict(passed=passed,scripts=scripts()))
