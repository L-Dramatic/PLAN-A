"""026 非正式小矩阵验收。不读取任务库。"""
import inspect
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from evaluate026 import write
from freeze026 import OUT, confirm, scripts
from metrics026 import assess, classify, contrast, metrics, truth
from predict026 import checkpoint, collect, one, select, validate
from score025 import score
from summarize026 import rebuild


def sample():
    rng = np.random.default_rng(26001)
    x = rng.normal(size=(13,8))
    y = .4*x+rng.normal(size=(7,13,8))
    plan = np.array([np.r_[b,rng.integers(13,size=9),rng.integers(7,size=45)]
                     for b in range(32)],dtype=np.int64)
    return x,y,plan


class Shared(unittest.TestCase):
    def test_replacement_shared(self):
        x,y,plan = sample()
        row = plan[0].copy()
        row[2] = row[1]
        row[10:20] = [1,1,2,2,3,3,4,5,6,0]
        xb,yb = select(x,y,row,9)
        np.testing.assert_array_equal(xb[0],xb[1])
        self.assertFalse(np.array_equal(yb[0],yb[1]))
        for i in range(9):
            for r in range(5):
                np.testing.assert_array_equal(yb[i,r],y[row[10+5*i+r],row[i+1],:])

    def test_input(self):
        x = np.broadcast_to(1.,(400,2000))
        y = np.broadcast_to(1.,(20,400,2000))
        p = SimpleNamespace(dataset="qnli",seed_mode="nested",margins=y,n=50000,alpha=.5,
                            train_idx=np.arange(6),query_idx=np.arange(4))
        t = SimpleNamespace(dataset="qnli",method="trak5",e_features=5,g=x[None],
                            train_idx=p.train_idx,query_idx=p.query_idx,subsets_sha16="test")
        validate("qnli",p,t,x,"test",{}, {})
        t.query_idx = t.query_idx[::-1]
        with self.assertRaises(ValueError):
            validate("qnli",p,t,x,"test",{}, {})

    def test_score_boundary(self):
        self.assertEqual(list(inspect.signature(score).parameters),"A B V H m r".split())
        x,y,p = sample()
        calls = []
        def spy(*args):
            calls.append(args)
            return score(*args)
        with patch("predict026.score",spy):
            one(x,y,p[0],9,True)
        self.assertEqual(len(calls),1)
        self.assertEqual(calls[0][4:],(9,5))
        self.assertTrue(all(a.shape==(8,) for a in calls[0][:4]))

    def test_zero_clip(self):
        a = np.ones(3)
        t,clips,floor,_ = score(a,np.array([.4,.8,-.9]),a,np.array([0.,4.,4.]),9,5)
        np.testing.assert_allclose(t["T"],[.4,1.,-1.])
        self.assertEqual(t["T_beta"][0],.4)
        self.assertEqual(t["T_J"][0],t["T_F"][0])
        self.assertEqual((clips["T"],floor),(2,2))

    def test_zero_truth(self):
        x,y,_ = sample()
        with self.assertRaises(ValueError):
            truth(x,np.ones_like(y))
        with self.assertRaises(ValueError):
            truth(x*0,y)
        _,lo,hi,_ = truth(x,np.repeat(y[:1],4,axis=0))
        self.assertEqual([*lo,*hi],list(range(8)))

    def test_explicit_covariance(self):
        rng = np.random.default_rng(26002)
        x = rng.normal(size=(24,6))
        for mat in (x,np.tile(x[:,0:1],(1,6))):
            _,out = metrics(mat,np.arange(3),np.arange(3,6),4)
            for j,z in enumerate(out):
                sub = mat[np.arange(24)//4!=j-1]
                cov = np.cov(sub.T,ddof=1)
                self.assertAlmostEqual(z["V_cross"],(cov.sum()-cov.trace())/36)
                self.assertAlmostEqual(z["V_ind"],cov.trace()/36)
                self.assertAlmostEqual(z["R_shared"],np.mean(sub.mean(1)**2))

    def test_cancel(self):
        x = np.tile([-.2,-.2,.2,.2],(16,1))
        _,out = metrics(x,[0,1],[2,3],4)
        self.assertLess(out[0]["K"],0)
        self.assertEqual(out[0]["R_shared"],0.)
        self.assertGreater(out[0]["single_mse"],0.)
        x = np.tile([[-1.]*4,[1.]*4],(8,1))
        _,out = metrics(x,[0,1],[2,3],4)
        self.assertLess(out[0]["U"],0)
        self.assertAlmostEqual(out[0]["R_ind"],.2)
        x = np.tile(x,(1,8))
        _,out = metrics(x,np.arange(16),np.arange(16,32),4)
        self.assertLess(out[0]["R_ind"],0)
        self.assertIsNone(out[0]["ind_rmse"])

    def test_gate(self):
        def verdict(u,v):
            return classify([dict(upper=u,lower=v)]*4)
        self.assertEqual(verdict(0.,-2.),"insufficient")
        self.assertEqual(verdict(1.,0.),"insufficient")
        self.assertEqual(verdict(-1.,-3.),"retain")
        self.assertEqual(verdict(2.,.01),"stop")
        self.assertEqual(classify([]),"incomplete")
        x = np.tile([[0.,0.],[1.,1.]],(8,1))
        _,result = metrics(x,[0],[1],4)
        _,zero = metrics(0*x,[0],[1],4)
        c = contrast(result[0],zero[0],x[:,0],0*x[:,0],np.arange(16))
        self.assertIsNone(c["rmse_pct"])
        self.assertAlmostEqual(c["se"],np.std(x[:,0],ddof=1)/4)
        self.assertEqual((c["loss"],c["tie"]),(8,8))

    def test_checkpoint_export_rebuild(self):
        x,y,plan = sample()
        inputs = dict(shape=list(y.shape),lock="mock")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for b in range(0,len(plan),4):
                checkpoint(root,inputs,plan[b:b+4],len(plan),x,y,9)
            with self.assertRaises(ValueError):
                checkpoint(root,dict(inputs,lock="wrong"),plan[:4],len(plan),m=9)
            bad = plan[:4].copy()
            bad[1,3] += 1
            with self.assertRaises(ValueError):
                checkpoint(root,inputs,bad,len(plan),m=9)
            with patch("predict026.score",side_effect=AssertionError):
                v,items,_ = collect(root,inputs,plan,4,9)
            result,tables = assess("mock",v,items,truth(x,y),4)
            with self.assertRaises(ValueError):
                assess("mock",v,items[:-1],truth(x,y),4)
            a,b = root/"a",root/"b"
            self.assertEqual(write(a,tables),write(b,tables))
            before = {p:p.read_bytes() for p in a.iterdir()}
            actual = rebuild(a,{"mock":result},32,4,8)
            self.assertEqual(actual["verdicts"]["mock"],result["verdict"])
            self.assertEqual(before,{p:p.read_bytes() for p in a.iterdir()})


if __name__=="__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Shared)
    tests = [t._testMethodName for t in suite]
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    OUT.mkdir(exist_ok=True,parents=True)
    confirm(OUT/"tests.json",dict(scripts=scripts(),passed=tests))
