"""附录 C、极端输入、隔离和断点测试。无正式观测。"""
import tempfile
from pathlib import Path
import subprocess
import sys
import unittest
import freeze030
from freeze038 import (OUT,ROOT,CONFIG,B,check,confirm,read,scripts,plans38,structure,get_plan,BANKS)
from predict038 import select,candidate,checkpoint
from reference038 import reference,remaining
from rank038 import build,ranks
from score038 import score,complete,noise
from metrics038 import compare,verdict,omit
from recompute038 import replay

freeze030.upstream()
import numpy as np
from scipy.stats import rankdata
from model038 import factors
from _rmse_corrected import _estimate

def ref(x,ma):
    r,m,q=ma.shape
    z=ma.mean(0)
    def corr(x,y):
        a=x-x.mean(0)
        b=y-y.mean(0)
        return (a*b).sum(0)/np.sqrt((a*a).sum(0)*(b*b).sum(0))
    n=corr(rankdata(x,axis=0),rankdata(z,axis=0)).mean()
    # tau-a. Only for small test arrays.
    i,j=np.triu_indices(m,k=1)
    t=(np.sign(x[i]-x[j])*np.sign(z[i]-z[j])).mean()
    s=((m+1)*n-3*t)/(m-2)
    p=corr(x,z)
    v=z.var(0,ddof=1)
    w=ma.var(0,ddof=1).mean(0)/(r*v)
    theta=np.clip(p/np.sqrt(np.maximum(1-w,.25)),-1,1).mean()
    c=(m-3)/(m-1)*w.mean()
    val,_,_=factors(m,r,n,s,p.mean(),theta,c,None)
    return val



class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build()

    def setUp(self):
        rng=np.random.default_rng(38)
        self.x=rng.normal(size=(2,70,9))
        self.y=rng.normal(size=(10,70,9))+.5*self.x[0]
        _,self.p,self.ix,_=next(plans38(10,70))
        self.row=np.r_[0,self.p,self.ix[:,:5].ravel()]

    def test_appendix(self):
        rng=np.random.default_rng(38073)
        for m in [32,64]:
            for r in [2,3]:
                for case in range(4):
                    x=rng.normal(size=(m,19))
                    ma=rng.normal(size=(r,m,19))+.4*x
                    if case==1: x,ma=np.round(x),np.round(ma)
                    if case==2: ma[:]=ma[0]
                    if case==3: x=-x
                    v=ref(x,ma)
                    assert abs(v['Orig']-_estimate('corrected',x,ma))<1e-11
                    if case==2:
                        assert abs(v['Ratio']-v['Orig'])<1e-11
                        assert abs(v['Ratio3']-v['Orig'])<1e-11
        print('16 synthetic comparisons passed')
        for m in (32,64):
            for r in (2,3):
                x=rng.normal(size=(2,m,19))
                y=np.round(rng.normal(size=(r,m,19)))
                score(x,y,endpoint=True)

    def test_fast(self):
        rng=np.random.default_rng(38073)
        for m in (32,64):
            for r in (2,3):
                for case in range(4):
                    x=rng.normal(size=(m,19))
                    ma=rng.normal(size=(r,m,19))+.4*x
                    if case==1: x,ma=np.round(x),np.round(ma)
                    if case==2: ma[:]=ma[0]
                    if case==3: x=-x
                    expected=ref(x,ma)
                    t=score(x[None],ma,endpoint=True)[0][0]
                    for key in expected:
                        if key!="Med":
                            self.assertAlmostEqual(t[key],expected[key],delta=1e-11)
                    if case==2:
                        self.assertAlmostEqual(t["F"],1.)
                        self.assertAlmostEqual(t["Ratio"],t["Orig"])
                    if case==1:
                        self.assertGreater(t["x_ties"],0)

    def test_physical(self):
        p,t=self.p,self.ix
        counts=structure(p,t[:,:5],10)
        sets=[]
        for m,r in CONFIG.values():
            x,ma=select(self.x,self.y,p,t,m,r)
            np.testing.assert_array_equal(x,self.x[:,p[:m]])
            np.testing.assert_array_equal(ma,np.stack([self.y[sorted(t[j,:r]),j] for j in p[:m]],axis=1))
            sets.append({(j,a) for j in p[:m] for a in t[j,:r]})
        h={(j,a) for j in range(70) for a in t[j,5:]}
        self.assertEqual(counts,[len(x) for x in sets]+[len(x&y) for i,x in enumerate(sets)
                          for y in sets[:i]]+[len(set.union(*sets)),len(h),len(h&set.union(*sets))])
        for bad in (p*0,p+1):
            with self.assertRaises(ValueError):
                structure(bad,t[:,:5],10)
        with self.assertRaises(ValueError):
            structure(p,t[:,:5]*0,10)

    def test_isolation(self):
        x,y,t=self.x,self.y,self.ix
        original=candidate(x,y,self.row,None)
        h=reference(x,y,self.row,(self.p,t),[ranks(a) for a in x])
        self.assertTrue(all("Ratio" not in z for z in h["out"]["H"]["vals"]))
        for cfg,(m,r) in CONFIG.items():
            a=y+3.
            j=self.p[:m]
            a[t[j,:r],j[:,None]]=y[t[j,:r],j[:,None]]
            self.assertEqual(original["out"][cfg],candidate(x,a,self.row,None)["out"][cfg])
        a=y.copy()
        a[t[:,:5],np.arange(70)[:,None]]+=2
        np.testing.assert_array_equal(remaining(y,t[:,:5]),remaining(a,t[:,:5]))
        self.assertEqual(h,reference(x,a,self.row,(self.p,t),[ranks(z) for z in x]))

    def test_fallback(self):
        for p,c,lam in [(1e-12,.3,2.),(.2,1.,-1.),(-.5,-.1,"NA"),(.3,.2,0.)]:
            v=complete(dict(m=32,r=2,p=p,theta=.5,s=1.1,N=.5,K=.3,chat=c,lam=lam),False)
            if abs(p)<=1e-12:
                self.assertEqual(v["mult_Plug"],1.)
            if c>=1 or c<0:
                for s in ["Ratio","Ratio3","Beta","Plug","Med","Num"]:
                    self.assertEqual(v["Orig"],v[s])
            self.assertEqual(v["rank_clip"],1)
        with self.assertRaises(ValueError):
            factors(64,2,0.,0.,1.,1.,np.nan,None)

    def test_noise(self):
        t=noise(np.ones(5),np.array([0.,1.5,2.,4.,6.]),2)
        self.assertEqual((t["floor"],t["equal"],t["nonpos"],t["tiny"],t["negative"]),(3,1,3,1,2))
        self.assertEqual(t["lam"],-1.5)
        self.assertEqual(noise(np.ones(3),np.full(3,2.),2)["lam"],"NA")
        for x,y in [(self.x*0,self.y),(self.x,self.y*0),(self.x,self.y*np.nan)]:
            with self.assertRaises(ValueError):
                score(x,y)

    def test_decision(self):
        z=np.zeros((32,2))
        v=z+[1.,-1.]
        for a,b,out in [(v,z,"refute"),(z,v,"confirm"),(v,v,"unchanged"),(v,-v,"insufficient")]:
            d=compare(a,b,z,np.arange(32))
            self.assertEqual(verdict(d),out)
        self.assertEqual(verdict(None),"incomplete")
        self.assertEqual(compare(v,z,z,np.arange(32))["delta"],1)
        rows=list(omit(v,z,z,[22,23]))
        self.assertEqual([t["n"] for t in rows],[16,16,32,32])
        self.assertTrue(all(t["decision"]=="refute" for t in rows))

    def test_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            args=Path(d),"candidate",dict(bank="cifar10",attrs=["P"],units=[22,23]),self.row[None]
            with self.assertRaises(ValueError):
                checkpoint(*args)
            checkpoint(*args,lambda row:candidate(self.x,self.y,row,(self.p,self.ix)))
            checkpoint(*args)
            with self.assertRaises(ValueError):
                checkpoint(*args[:2],dict(**args[2],drift=True),args[3])
            next(Path(d).glob("*.json")).write_bytes(b"{}")
            with self.assertRaises(KeyError):
                checkpoint(*args)


if __name__=="__main__":
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Tests)
    names=[t._testMethodName for t in suite]
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise SystemExit(1)
    for bank in BANKS:
        get_plan(bank)
    history=subprocess.check_output([sys.executable,"-B",ROOT/"tools/history038.py"],cwd=ROOT).replace(b"\r\n",b"\n")
    path=OUT/"history.txt"
    if not path.exists():
        with path.open("xb") as f:
            f.write(history)
    check(path.read_bytes()==history,"history")
    confirm(OUT/"tests.json",dict(passed=names,scripts=scripts(),build=read("build.json")))
