"""正式数据加载前的合成测试。"""
import unittest
import tempfile
from pathlib import Path
import numpy as np
from freeze042 import OUT,CFG,read,confirm,scripts,plans,selection,paired42
from rank042 import build,ranks,correlate
from score042 import score,combine
from run042 import block
from metrics042 import decide,stats

class Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build()

    def test_split(self):
        self.assertEqual(len(plans()),32)
        h,p,s,q=paired42(511)
        with self.assertRaises(ValueError):
            selection(h,p,np.array([h[0],s[0]]))
        with self.assertRaises(ValueError):
            selection(h,p,np.repeat(s[0],2))

    def test_layout(self):
        rng=np.random.default_rng(42)
        q=np.stack([rng.choice(96,64,replace=False) for _ in range(64)])
        for m,r in (*CFG,(300,20)):
            x=rng.normal(size=(m,96))
            y=.4*x+rng.normal(size=(r,m,96))
            a=score(x,y,q,m!=300)["groups"]
            for i in (0,33,63):
                sub=score(x[:,q[i]],y[:,:,q[i]],None,m!=300)["groups"]
                for key,vals in sub.items():
                    self.assertAlmostEqual(vals[0],a[key][i],delta=1e-11)
            with self.assertRaises(ValueError):
                score(x,y,q*0)

    def test_author_and_noise(self):
        rng=np.random.default_rng(51)
        q=paired42(0)[-1]
        for m,r in ((50,2),(200,3),(300,20)):
            x=rng.normal(size=(m,2000))
            y=-.5*x+rng.normal(size=(r,m,2000))
            if m==50:
                y=np.repeat(y[:1],2,axis=0)
            if m==200:
                y=np.round(y)
            a=score(x,y,q,m!=300,True)["groups"]
            self.assertLess(a["Orig"][-1],0)
            if m==50:
                np.testing.assert_allclose(a["Orig"],a["Plug"],rtol=0,atol=1e-12)
            if m==200:
                self.assertGreater(a["y_ties"][-1],0)

    def test_ties(self):
        x=np.tile(np.arange(50.)[:,None]//3,(1,8))
        s,k=correlate(ranks(x),ranks(-x))
        i,j=np.triu_indices(50,1)
        np.testing.assert_array_equal(k,-(x[i]!=x[j]).mean(0))
        np.testing.assert_allclose(s,-1)
        with self.assertRaises(ValueError):
            ranks(x*0)

    def test_limits(self):
        s,p,t,w=np.array([[1.2,1e-12,.4,.1],[.9,-1.1e-12,.7,.9],
                          [-.4,.3,.3,2.],[.2,.1,.2,-1.]]).T
        a=combine(50,s,p,t,w,True)
        self.assertEqual(a["fallback"].tolist(),[True,False,True,True])
        self.assertTrue(a["bridge"][1] and a["rank_clip"][0] and a["plug_clip"][1])
        back=a["fallback"]
        np.testing.assert_array_equal(a["Orig"][back],a["Plug"][back])
        with self.assertRaises(ValueError):
            combine(50,s,p,t,w*np.nan,True)
        x=np.arange(50.)[:,None]
        y=np.stack([-4*x,6*x])
        z=score(x,y)["groups"]
        self.assertEqual((z["clip"],z["floor"]),([1],[1]))

    def test_gate(self):
        n,z,p=[stats(np.full(512,x)) for x in (-1.,0.,1.)]
        self.assertEqual([decide(a,b) for a,b in ((n,p),(p,p),(n,n),(n,z),(z,p),(n,None))],
                         ["confirm","refute","refute","insufficient","insufficient","incomplete"])
        self.assertEqual(decide(dict(lo=-1,hi=0),p),"insufficient")
        self.assertEqual(decide(n,dict(lo=0,hi=1)),"insufficient")

    def test_receipt(self):
        with tempfile.TemporaryDirectory(dir=OUT) as d:
            f=Path(d)/"block.json"
            key=dict(first=0)
            block(f,key,lambda:[1,2])
            self.assertEqual(block(f,key)[0],[1,2])
            with self.assertRaises(ValueError):
                block(f,dict(first=16))
            f.write_bytes(f.read_bytes().replace(b"[\n      1,",b"[\n      9,"))
            with self.assertRaises(ValueError):
                block(f,key)

if __name__=="__main__":
    tests=unittest.defaultTestLoader.loadTestsFromTestCase(Protocol)
    names=[x._testMethodName for x in tests]
    if not unittest.TextTestRunner(verbosity=2).run(tests).wasSuccessful():
        raise SystemExit(1)
    confirm(OUT/"tests.json",dict(scripts=scripts(),passed=names,build=read("build")))
