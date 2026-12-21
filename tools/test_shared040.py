"""合成数据与附录验收，不打开新参考。"""
import tempfile
import unittest
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from source040 import rows40,B,J,Q,OUT,ROOT,read,confirm,check,digest
from panel040 import score,ranks,coefficients
from score039 import groups
from freeze040 import checkpoint,scripts
from pair040 import paired
from predict040 import forecast
from metrics040 import movement,mechanism,process,decide
from appendix040 import predict,curve
from rank040 import build


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build()

    def test_rows(self):
        rng=np.random.default_rng(40)
        mask=rng.permutation(300)
        out,rnd=rows40(mask,40,0)
        assert not set(out)&set(mask[:64]) and set(rnd)&set(mask[:64])
        assert set(out)==set(range(300))-set(mask[:64])
        with self.assertRaises(ValueError):
            rows40(mask*0,40,0)

    def test_rules(self):
        a,b,z=dict(lower=-2,upper=-1),dict(lower=1,upper=2),dict(lower=0,upper=0)
        assert [decide(x,y) for x,y in [(a,b),(b,a),(a,a),(z,b),(a,z),(None,b)]]==[
            "confirm","refute","refute","insufficient","insufficient","incomplete"]
        x=groups(32,2,np.array([[2.,-1e-12,.6,.2],[-.8,.01,.4,.1],[.4,.2,.3,2.]]))
        assert x["small"][0] and x["fallback"][2] and x["rank_clip"][0] and x["bridge_Orig"][1]
        assert x["Orig"][1]<0
        with self.assertRaises(ValueError):
            ranks(np.zeros((8,3)))
        assert (ranks(np.array([[0.,0.],[0.,2.],[1.,2.]]))[2]==1).all()
        with self.assertRaises(ValueError):
            groups(32,2,np.array([[np.nan,0.,0.,1.]]))

    def test_movement(self):
        g=np.tile([-1.,3.],(B,1))
        for t in (np.zeros_like(g),np.ones_like(g)*2,g-1):
            d=(-2*g*t).mean(1)
            z=movement(g,t,g*g,t*t,g*t,g*0,d)
            assert z["location"]==-2*t.mean() and z["covariance"]==-2*np.cov(g.ravel(),t.ravel(),ddof=0)[0,1]
        a=np.zeros((8,J))
        a[4]=[1.,-1.]*32
        h=np.zeros((3,J))
        h[2]=1.
        m,v,d,e=paired(a,h)
        assert d[0,0]==1 and d[1,0]==1 and d[2,0]==1 and e==0 and d[0,1]==0
        a[0]=2.
        assert paired(a,h)[2][0,0]<0
        a[0]=np.nan
        with self.assertRaises(ValueError):
            paired(a,h)
        var,c=mechanism(v,64)
        assert var[0,4]==64/63 and c[0,4]<0 and not mechanism(v,Q)[0].any()

    def test_flow(self):
        rng=np.random.default_rng(40)
        x=rng.normal(0,.05,(B,2,8,8,2))
        h=rng.normal(0,.05,(B,2,8,3,2))
        m,r,d,err=paired(x,h)
        counts=np.zeros((B,2,3,6))
        counts[...,5]=1
        t=defaultdict(list)
        process(t,"cifar10","P",[24,25],64,m,r,d,counts,np.zeros((B,2,3,8,11)))
        assert len(t["movement"])==72 and len(t["summary"])==96 and len(t["comparison"])==192
        assert sum(v["count"] for v in t["signs"])==B*12

    def test_prediction(self):
        z=np.random.default_rng(8).normal([.18,.19,.25],[.05,.03,.05],(3,Q,3))
        c,e=coefficients(*z,[curve(x)[0] for x in z],True)
        assert e<1e-11 and np.allclose(c[:5],predict(*z))
        assert forecast(c,.5)[-1,4]==c[0]
        z[1,:,1]=0
        assert coefficients(*z,[0,0,0],True)[0][-1]==1

    def test_tamper(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)
            checkpoint(p,"test",{},lambda:({"x":np.ones(1)},{}))
            checkpoint(p,"test",{})
            with self.assertRaises(ValueError):
                checkpoint(p,"test",{"drift":1})
            (p/"test.npz").write_bytes(b"bad")
            with self.assertRaises(ValueError):
                checkpoint(p,"test",{})


if __name__=="__main__":
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Tests)
    names=[t._testMethodName for t in suite]
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise SystemExit(1)
    history=subprocess.check_output([sys.executable,"-B",ROOT/"tools/appendix040.py"],cwd=ROOT).replace(b"\r\n",b"\n")
    path=OUT/"history.txt"
    if not path.exists():
        with path.open("xb") as f:
            f.write(history)
    check(path.read_bytes()==history and b"flip 415 0" in history and b"vs Plug 11 61 56" in history,"history")
    confirm(OUT/"tests.json",dict(passed=names,history=digest(path),scripts=scripts(),build=read("build")))
