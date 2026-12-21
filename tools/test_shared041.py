"""仅合成输入与历史公开汇总。"""
import tempfile
from pathlib import Path
import subprocess
import sys
import unittest
import freeze030
import numpy as np
from freeze041 import (OUT,ROOT,CONFIG,B,check,confirm,read,scripts,plans41,structure,get_plan,BANKS,Ks,Q)
from predict041 import select,candidate,checkpoint
from reference041 import remaining
from rank041 import build,ranks,correlate
from score041 import groups,score,prefix,fields
from metrics041 import decide,stat,contrast
from pair041 import aggregate
from scipy.stats import rankdata
freeze030.upstream()


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build()

    def setUp(self):
        rng=np.random.default_rng(39)
        self.x=rng.normal(size=(2,70,Q))
        self.y=rng.normal(size=(10,70,Q))+.5*self.x[0]
        _,self.p,self.ix,self.ids,*_=next(plans41(10,70))
        self.row=np.r_[2,self.p,self.ix[:,:5].ravel()]

    def test_ties_constant(self):
        a=np.round(self.x[0,:32,:30])
        b=-a
        r=ranks(a)
        n,t=correlate(r,ranks(b))
        i,j=np.triu_indices(32,1)
        np.testing.assert_allclose(t,-(a[i]!=a[j]).mean(0))
        np.testing.assert_allclose(n,-1)
        np.testing.assert_array_equal(r[1].T,2*rankdata(a,axis=0))
        with self.assertRaises(ValueError):
            ranks(a*0)
        with self.assertRaises(ValueError):
            score(self.x,self.y*0,self.ids)

    def test_endpoint(self):
        y=self.y[:2,:32]
        x=self.x[:1,:32]
        for z in (np.round(y),np.repeat(y[:1],2,axis=0)):
            vals,a=score(x,z,self.ids,endpoint=True)
            assert a[0]["author"]<1e-11
            d=dict(zip(fields(False),vals[0].T))
            if z is not y and np.array_equal(z[0],z[1]):
                np.testing.assert_allclose(d["Orig"],d["Ratio"])
            else:
                assert d["floor"].sum()>0 and d["x_ties"].sum()==0 and d["y_ties"].sum()>0

    def test_limits(self):
        v=groups(32,2,np.array([[2.,1e-12,.7,.1],[1.,-1.1e-12,.7,.2],
                                [.1,.2,.4,2.],[-.4,-.3,-.3,-1.]]))
        assert v["small"].tolist()==[True,False,False,False]
        assert v["rank_clip"][0] and v["bridge_Orig"][1] and v["Orig"][1]<0
        assert v["fallback"].tolist()==[True,False,True,True]
        for k in ("Ratio","Plug"):
            np.testing.assert_array_equal(v["Orig"][v["fallback"]],v[k][v["fallback"]])
        with self.assertRaises(ValueError):
            groups(32,2,np.array([[np.nan,.1,.1,0]]))

    def test_order(self):
        a=np.array([[.9,.3,.7,.1],[-.5,.4,.6,.3]])
        assert abs(groups(32,2,a)["Orig"].mean()-groups(32,2,a.mean(0,keepdims=True))["Orig"][0])>.01
        v=self.x[0,:4]
        p=prefix(v,self.ids)
        for j,k in enumerate(Ks[:-1]):
            np.testing.assert_allclose(p[64*j+31],v[:,self.ids[31,:k]].mean(1),atol=1e-14)
        np.testing.assert_array_equal(p[-1],v.mean(1))

    def test_pair(self):
        a=np.zeros((64,len(fields(False))))
        h=np.zeros((64,len(fields(True))))
        a[:,fields(False).index("Orig")]=[1.,-1.]*32
        h[:,fields(True).index("Orig")]=[.5,-.5]*32
        v,names=aggregate(a,h)
        t=dict(zip(names,v))
        assert t["loss_Orig"]==.25 and t["err_Orig"]==0
        x=np.ones(32)
        y=x*0
        n,p,z=[contrast(a,b) for a,b in [(y,x),(x,y),(x,x)]]
        assert [decide(a,b) for a,b in ((n,p),(p,p),(n,n),(z,p),(p,z),(p,None))]==[
            "refute","confirm","refute","insufficient","insufficient","incomplete"]
        assert decide(n,p,True)=="confirm" and decide(p,n,True)=="refute"
        assert stat(x)["n"]==32

    def test_scale(self):
        from score041 import scale41
        from model037 import coefficients
        from audit038 import direct
        c=np.array([0,.01,.15,.4,.65,.75,.9,.99])
        for m in (32,48,64):
            for r in (2,3):
                for fn in (coefficients,direct):
                    target=[fn(m,r,0.)[0]/fn(m,r,z)[0] for z in c]
                    np.testing.assert_allclose(scale41(m,r,c),target,rtol=0,atol=1e-9)

    def test_history_half(self):
        from score039 import groups as old
        for m in (32,48,64):
            for r in (2,3):
                a=np.array([[.2,.13,.18,.6],[-.3,-.23,-.31,.4]])
                v=groups(m,r,a)
                if m!=48:
                    for n,t in old(m,r,a).items():
                        np.testing.assert_array_equal(v[n],t)
                R,P=v["Ratio"],v["Plug"]
                np.testing.assert_array_equal(v["Half"],(R+P)/2)
                np.testing.assert_allclose((v["Half"]-.1)**2,
                    ((R-.1)**2+(P-.1)**2)/2-(R-P)**2/4,atol=1e-14)
                assert (R!=P).any()

    def test_full_layout(self):
        from metrics041 import curves
        from forecast041 import forecast
        from figure041 import draw
        a=candidate(self.x,self.y,self.row,None)
        v=np.stack([i["vals"] for i in a["out"].values()])
        h=v[0:1,:,:,0:len(fields(True))].copy()
        h[...,fields(True).index("Orig")]=0.31
        m,names=aggregate(v,h)
        vals=np.broadcast_to(m[None,:,:,None,:],(512,5,2,10,len(names)))
        t=curves("cifar10","P",vals,names,[r for r in forecast() if r["attr"]=="P" and r["bank"]=="cifar10"])
        assert len(t["forecast"])==210 and len(t["summary"])==200 and len(t["leave_one"])==70
        with tempfile.TemporaryDirectory() as d:
            draw(t,Path(d)/"sample.svg")

    def test_physical(self):
        p,t=self.p,self.ix
        counts=structure(p,t[:,:5],10)
        sets=[]
        for m,r in CONFIG.values():
            x,ma=select(self.x,self.y,p,t,m,r)
            np.testing.assert_array_equal(x,self.x[:,p[:m]])
            np.testing.assert_array_equal(ma,np.stack([self.y[sorted(t[j,:r]),j] for j in p[:m]],axis=1))
            sets.append({(j,a) for j in p[:m] for a in t[j,:r]})
        h={(j,a) for j in p[64:] for a in t[j,5:]}
        self.assertEqual(counts,[len(x) for x in sets]+[len(x&y) for i,x in enumerate(sets)
                          for y in sets[:i]]+[len(set.union(*sets)),len(h),len(h&set.union(*sets))])
        for bad in (p*0,p+1):
            with self.assertRaises(ValueError):
                structure(bad,t[:,:5],10)
        with self.assertRaises(ValueError):
            structure(p,t[:,:5]*0,10)

        h=remaining(self.y,t[:,:5])
        np.testing.assert_array_equal(h,np.stack([self.y[sorted(j[5:]),i] for i,j in enumerate(t)],axis=1))

    def test_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            args=Path(d),"candidate",dict(bank="cifar10",attrs=["P"],units=[26,27]),self.row[None]
            with self.assertRaises(ValueError):
                checkpoint(*args)
            checkpoint(*args,lambda row:candidate(self.x,self.y,row,None))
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
    history=subprocess.check_output([sys.executable,"-B",ROOT/"tools/appendix041.py"],cwd=ROOT).replace(b"\r\n",b"\n")
    path=OUT/"history.txt"
    if not path.exists():
        with path.open("xb") as f:
            f.write(history)
    check(path.read_bytes()==history,"history")
    from forecast041 import forecast
    pred=list(forecast())
    check(len(pred)==40,"forecasts")
    confirm(OUT/"forecast.json",pred)
    confirm(OUT/"tests.json",dict(passed=names,scripts=scripts(),build=read("build.json")))
