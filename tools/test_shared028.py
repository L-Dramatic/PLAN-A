"""正式数组之外的异方差、相关查询与端到端验收。"""
from itertools import product
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from evaluate028 import write
from forecast028 import boundary,coeff,forecasts,influence,population,risk,unit
from freeze028 import CONFIG,OUT,PIN,confirm,plan,scripts,sha
from metrics028 import analysis,gate,interval,pairing,tests
from predict028 import T,checkpoint,collect,one,slices
from summarize028 import rebuild


def synthetic():
    rng = np.random.default_rng(133)
    xs = {i:rng.normal(size=(7,4)) for i in "SEP"}
    mu = rng.normal(size=(7,4))
    eps = rng.normal(size=(3,7,1))+.1*rng.normal(size=(3,7,4))
    y = mu+np.arange(1,8)[None,:,None]*eps/4
    rows = np.array([np.r_[b,rng.integers(7,size=250),rng.integers(3,size=1750)]
                     for b in range(16)],dtype="<i8")
    return xs,y,rows


class Budget(unittest.TestCase):
    def test_tuple_enumeration(self):
        xs,y,_ = synthetic()
        mu = y.mean(0)
        d,sd = unit(mu)
        eps = (y-mu)/sd
        x = unit(xs["S"])[0]
        t = (x*d).mean(0)
        a,l,w = influence(x,d,t,eps)
        c = coeff(a,l,w)
        self.assertLess(max(c["residual"]),1e-13)
        for s,j,k in product(range(7),range(3),range(3)):
            self.assertAlmostEqual(w[s,j,k],-.5*np.mean(t*eps[j,s]*eps[k,s]))
        for r in (2,5):
            tuples = np.array(list(product(range(3),repeat=r)))
            e = eps[tuples]
            z = d+e.mean(1)
            linear = np.mean(x*z-t*(x*x+z*z-e.var(1,ddof=1)/r)/2,axis=2)
            terms = [w[:,tuples[:,j],tuples[:,k]] for j in range(r) for k in range(r) if j!=k]
            split = a[:,None]+l[:,tuples].mean(2)+np.mean(terms,axis=0)
            np.testing.assert_allclose(split,linear.T,atol=1e-13)
            self.assertAlmostEqual(linear.var(),risk(c["C"],r)*500/r)

    def test_same_and_zero_noise(self):
        xs,y,_ = synthetic()
        xs["S"] = xs["E"]
        fc,_ = population(xs,np.repeat(y[:1],3,axis=0))
        self.assertEqual(fc["coeff"]["S-E"]["C"],[0.,0.,0.])
        for v in fc["coeff"].values():
            self.assertLess(sum(v["C"][1:]),1e-26)
        with self.assertRaises(ValueError):
            unit(np.ones((3,4)))

    def test_floor_and_clip(self):
        v = np.ones(4)
        out,f,n,c = T(v,2*v,v,np.array([0,1.5,2.,3.]),2)
        self.assertEqual((f,n,c),(2,2,4))
        b = boundary(np.array([1.,6.,7.]),dict(S=v[:3]),2)
        self.assertEqual((b["above"],b["equal"]),(1,1))
        with self.assertRaises(ValueError):
            T(v*0,v,v,v,2)

    def test_gate_and_exchange(self):
        cs = {k:dict(C=[1,0,4],L2=.012,L5=.012) for k in ("S","E","P","S-E","S-P","E-P")}
        fc = forecasts(cs)
        self.assertEqual(fc["direction"],"tie")
        x = np.arange(9.)-3
        np.testing.assert_array_equal(tests(x,fc)["direction"],0)
        self.assertEqual(interval(x*0)["sign"],"uncertain")
        self.assertEqual(gate(["negative","uncertain"]),"insufficient")
        self.assertEqual(gate(["positive","uncertain"]),"stop")
        f = dict(p=.75,h0=0.,h1=-.25,h2=.5)
        a,b = tests(x,f),tests(-x,{k:-v for k,v in f.items()})
        for k in a:
            np.testing.assert_allclose(a[k],b[k])

    def test_nested_isolation(self):
        self.assertEqual(sha(plan()),PIN)
        xs,y,rows = synthetic()
        a,u = slices(rows,"A")
        b,t = slices(rows,"B")
        d,v = slices(rows,"Bp")
        np.testing.assert_array_equal(a[:,:100],b)
        np.testing.assert_array_equal(b,d)
        np.testing.assert_array_equal(u[:,:100],t[:,:,:2])
        self.assertFalse(np.array_equal(t,v))
        for j in (u,t,v):
            self.assertEqual(j[0].size,500)
        for p,w in ((a,u),(b,t),(d,v)):
            full,m = one(xs,y,p[0],w[0],0,True)
            self.assertTrue(m["duplicate"] and m["distinct"]<len(p[0]))
            for j,i in enumerate(xs):
                single,_ = one({i:xs[i]},y,p[0],w[0],0,False)
                np.testing.assert_array_equal(full[j],single[0])

    def test_direct_cross(self):
        x,y,u,v = np.random.default_rng(22).normal(size=(4,8))
        direct = np.mean([((x[i]-y[j])**2+(u[i]-v[j])**2)/2
                          for i,j in product(range(8),repeat=2) if i!=j])
        self.assertAlmostEqual(pairing(x,y,u,v)[2],direct)
        np.testing.assert_allclose(pairing(x,y,u,v),pairing(y,x,v,u))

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
                with patch("predict028.one",side_effect=AssertionError):
                    blocks[c] = collect(root,binding,c,rows,4)[:2]
                for key in ("lock","sha256","inputs"):
                    with self.assertRaises(ValueError):
                        collect(root,{**binding,key:"bad"},c,rows,4)
            result,tables = analysis(blocks,targets,fc,4)
            without = analysis({k:blocks[k] for k in "AB"},targets,fc,4)[0]
            self.assertEqual(result["verdict"],without["verdict"])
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
