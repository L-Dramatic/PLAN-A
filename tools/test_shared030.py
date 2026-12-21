"""正式数组之外的异方差、相关查询与端到端验收。"""
from itertools import combinations,product
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from evaluate030 import write
from forecast030 import boundary,interpolate,population,unit
from freeze030 import CONFIG,OUT,PIN,confirm,plan,scripts,sha
from metrics030 import analysis,gate,interval,risk,tests
from predict030 import T,checkpoint,collect,one,slices
from summarize030 import rebuild


def synthetic():
    rng = np.random.default_rng(133)
    xs = {i:rng.normal(size=(7,4)) for i in ("E","Tn","P")}
    mu = rng.normal(size=(7,4))
    eps = rng.normal(size=(3,7,1))+.1*rng.normal(size=(3,7,4))
    y = mu+np.arange(1,8)[None,:,None]*eps/4
    rows = np.array([np.r_[b,rng.integers(7,size=250),rng.integers(3,size=1250)]
                     for b in range(16)],dtype="<i8")
    return xs,y,rows


class Budget(unittest.TestCase):
    def test_endpoints_and_subsets(self):
        xs,y,_ = synthetic()
        fc,tau = population(xs,y)
        d,sd = unit(y.mean(0))
        eps = (y-y.mean(0))/sd
        parts = {}
        for i,v in xs.items():
            x,_ = unit(v)
            t = tau[i]
            a = x*d-t*(x*x+d*d)/2
            l = (x-t*d)*eps
            # 小矩阵穷举有序副本对，保留 t=u。
            w = np.array([-.5*t*eps[j]*eps[k] for j,k in product(range(3),repeat=2)])
            parts[i] = a,l,w
        for i,j in combinations(xs,2):
            parts[i+"-"+j] = tuple(x-y for x,y in zip(parts[i],parts[j]))
        for i,p in parts.items():
            for k in range(1,5):
                subsets = list(combinations(range(4),k))
                direct = [factor*np.mean([np.mean(h[...,s].mean(-1)**2) for s in subsets])
                          for h,factor in zip(p,(1,1,2))]
                got = interpolate(fc["coeff"][i],k,4)
                np.testing.assert_allclose(got["C"],direct,atol=1e-13)
                e = p[0][0]
                self.assertAlmostEqual(risk(e.mean(),(e*e).mean(),k,4),
                                       np.mean([e[list(s)].mean()**2 for s in subsets]))

    def test_zero_and_sign(self):
        xs,y,_ = synthetic()
        a = xs["E"]
        z = np.repeat(a[None],3,axis=0)
        fc,tau = population(dict(E=a,Tn=a,P=-a),z)
        np.testing.assert_allclose(tau["E"],1)
        np.testing.assert_allclose(tau["P"],-1)
        for key in ("full","one"):
            self.assertEqual(fc["coeff"]["E-Tn"][key],[0.,0.,0.])
            self.assertLess(sum(fc["coeff"]["E"][key][1:]),1e-25)
        self.assertEqual(fc["coeff"]["E-Tn"]["risks"]["4"]["ratio"],"NA")
        with self.assertRaises(ValueError):
            unit(np.ones((3,4)))

    def test_boundary(self):
        v = np.ones(4)
        out,f,n,c = T(v,2*v,v,np.array([0,1.5,2.,3.]),2)
        self.assertEqual((f,n,c),(2,2,4))
        b = boundary(np.array([1.,6.,7.]),dict(P=v[:3]),2)
        self.assertEqual((b["above"],b["equal"]),(1,1))
        with self.assertRaises(ValueError):
            T(v*0,v,v,v,2)

    def test_equal(self):
        t = interpolate(dict(one=[1.,0.,4.],full=[1.,0.,4.]),4,4)
        self.assertEqual(t["direction"],"tie")
        x = np.arange(9.)-3
        fc = dict(p=0.,h0=0.,h1=1.,h_scale=-.25,h_short=-.5)
        np.testing.assert_array_equal(tests(x,fc)["direction"],0)
        self.assertEqual(interval(x*0)["sign"],"uncertain")
        self.assertEqual(gate(["negative","uncertain"]),"insufficient")
        self.assertEqual(gate(["positive","uncertain"]),"stop")

    def test_nested_isolation(self):
        self.assertEqual(sha(plan()),PIN)
        xs,y,rows = synthetic()
        a,u = slices(rows,"A")
        b,t = slices(rows,"B")
        np.testing.assert_array_equal(a[:,:100],b)
        np.testing.assert_array_equal(u[:,:100],t[:,:,:2])
        for j in (u,t):
            self.assertEqual(j[0].size,500)
        for p,w in ((a,u),(b,t)):
            full,m = one(xs,y,p[0],w[0],0,True)
            self.assertTrue(m["duplicate"] and m["distinct"]<len(p[0]))
            for j,i in enumerate(xs):
                single,_ = one({i:xs[i]},y,p[0],w[0],0,False)
                np.testing.assert_array_equal(full[j],single[0])

    def test_seals_rebuild_and_omission(self):
        xs,y,rows = synthetic()
        fc,targets = population(xs,y)
        binding = dict(lock="a",sha256="b",inputs="c",attrs=list(xs),q=4)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            blocks = {}
            for c in CONFIG:
                for start in range(0,16,4):
                    checkpoint(root,binding,c,rows[start:start+4],16,xs,y)
                with patch("predict030.one",side_effect=AssertionError):
                    blocks[c] = collect(root,binding,c,rows,4)[:2]
                for key in ("lock","sha256","inputs"):
                    with self.assertRaises(ValueError):
                        collect(root,{**binding,key:"bad"},c,rows,4)
            result,tables = analysis(blocks,targets,fc,4)
            short = {i:xs[i] for i in ("E","P")}
            info,ref = population(short,y)
            available = {c:(v[:,[0,2]],items) for c,(v,items) in blocks.items()}
            self.assertEqual(analysis(available,ref,info,4)[0]["verdict"],"incomplete")
            self.assertEqual(analysis({"A":blocks["A"]},targets,fc,4)[0]["verdict"],"incomplete")
            a,b = root/"a",root/"b"
            self.assertEqual(write(a,tables,fc),write(b,tables,fc))
            before = {p:p.read_bytes() for p in a.iterdir()}
            checks = rebuild(a,result,dict(B=16,Q=4,chunk=4,config=CONFIG))
            self.assertEqual(result["changes"],checks["changes"])
            self.assertEqual(before,{p:p.read_bytes() for p in a.iterdir()})
            bad = rows.copy()
            bad[0,1] += 1
            with self.assertRaises(ValueError):
                collect(root,binding,"A",bad,4)
            with (root/"pred_A_0000.npy").open("ab") as f:
                f.write(b"corrupt")
            with self.assertRaises(ValueError):
                collect(root,binding,"A",rows,4)


if __name__=="__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Budget)
    names = [t._testMethodName for t in suite]
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    OUT.mkdir(exist_ok=True,parents=True)
    confirm(OUT/"tests.json",dict(scripts=scripts(),passed=names))
