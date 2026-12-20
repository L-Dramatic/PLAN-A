"""024 合成闭环、计划、统计与复用测试。测试不读取新库。"""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np

import freeze024 as design
from export024 import write
from metrics024 import gap, mechanism, primary, paired, decompose, pair
from run024 import assemble, checkpoint, checkpoint_key, evaluate, validate
import summarize024 as independent


class TestExtrapolate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta = design.upstream()
        cls.raw,cls.lookup,cls.jobs = design.plans()

    def test_contamination(self):
        for i,j in ((1,201),(401,406),(403,402)):
            row = self.raw[0].copy()
            row[i] = row[j]
            with self.assertRaises(ValueError):
                design.validate(row,0)

    def test_dispatch(self):
        with self.assertRaises(ValueError):
            pair({},100,"C")
        for m,p in [(200,"M"),(400,"L"),(100,"L")]:
            with self.assertRaises(ValueError):
                evaluate(dict(m=np.arange(m),g=np.arange(5),key=(0,p,"I")),
                         np.zeros((5,m,2)),np.zeros((m,2)),None)

    def test_reuse(self):
        i = self.lookup[0,"M","J"]
        self.assertEqual(self.lookup[199,"M","J"],i)
        self.assertEqual(self.jobs[i]["uses"],200)
        self.assertTrue(self.jobs[i]["deep"])
        self.assertEqual(len(self.jobs),2783)
        self.assertEqual(len(self.lookup),3000)
        self.assertEqual({self.lookup[k] for k in self.lookup if k[0] in (0,199)},
                         {i for i,z in enumerate(self.jobs) if z["deep"]})

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            independent.index([dict(b="1")]*2,"b",[(1,)])

    def test_wrong_input(self):
        y = np.broadcast_to(0.,(20,400,2000))
        g = np.broadcast_to(1.,(400,2000))
        stamp = self.meta["bank"]
        pool = SimpleNamespace(dataset="qnli",n=50000,alpha=.5,seed_mode="nested",margins=y,
                               train_idx=np.arange(10),query_idx=np.arange(5))
        tda = SimpleNamespace(dataset="qnli",e_features=5,method="trak5",g=g[None],
                              train_idx=pool.train_idx,query_idx=pool.query_idx[::-1])
        with self.assertRaises(ValueError):
            validate(pool,tda,g,stamp,stamp)
        tda.query_idx = pool.query_idx
        with self.assertRaises(ValueError):
            validate(pool,tda,g,stamp,{})
        with self.assertRaises(ValueError):
            validate(pool,tda,-g,stamp,stamp)

    def test_resume(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            key = self.lookup[0,"M","J"]
            row,stage = checkpoint_key(key,self.jobs[key])
            checkpoint(root,"input",row,stage,lambda:7)
            self.assertEqual(checkpoint(root,"input",row,stage,self.fail),7)
            with self.assertRaises(ValueError):
                checkpoint(root,"wrong",row,stage)
            row[-1] -= 1
            with self.assertRaises(ValueError):
                checkpoint(root,"input",row,stage)

    def test_strict_C(self):
        for x in (design.LO,design.HI):
            self.assertEqual(primary(x)["nearest"],"tie")
            self.assertEqual(primary(x)["decision"],"stop")
        for i,v in enumerate(design.V):
            self.assertEqual(primary(v)["nearest"],"v"+str(i))
        self.assertEqual(primary(design.V[1])["decision"],"retain")
        self.assertGreater(primary(.03)["outside"],0)

    def test_invalid(self):
        for v in (None,float("nan"),float("inf")):
            self.assertEqual(primary(v)["decision"],"incomplete")
        self.assertIsNone(gap(np.ones(1),np.array([1e-12])))
        self.assertIsNone(gap(np.array([np.nan]),np.ones(1)))
        z = paired((np.ones(2),np.array([1.,0.])),(np.ones(2),np.ones(2)))
        self.assertEqual((z["missing"],z["off_missing"]),(1,1))

    def test_strict_theta(self):
        for v in (.5,1.5):
            self.assertEqual(mechanism(v,0.,1.)["hit"],0)
        self.assertEqual(mechanism(1.,0.,1.)["hit"],1)

    def test_forecast(self):
        p = design.historical()
        self.assertEqual(tuple(p["points"]),independent.V)
        self.assertEqual(p["bounds"],[independent.LO,independent.HI])
        self.assertEqual(p["p"],independent.P)

    def test_weight(self):
        def sample(u,f):
            return dict(theta=.2,rho=.2,U=u,fallback=f,C=None,reason="")
        items = {(0,p,k):sample(u,0) for p,u in zip(design.PANELS,[.2,.3,.4]) for k in ("I","J")}
        for p in design.PANELS:
            items[0,p,"I"]["U"] = .1
        items[0,"M","J"]["fallback"] = 1
        decompose(items)
        self.assertIsNone(items[0,"M","I"]["C_fixed"])
        for p,u in (("L",.3),("Rhalf",.4)):
            self.assertAlmostEqual(items[0,p,"I"]["C_fixed"],u)

    def test_ratio_order(self):
        x,y = np.array([2.,5.]),np.array([1.,9.])
        self.assertAlmostEqual(gap(x,y),-30.)
        self.assertNotAlmostEqual(gap(x,y),100*((x/y).mean()-1))

    def test_synthetic_pipeline(self):
        import _heldout
        import _rmse_corrected as base
        rng = np.random.default_rng(24)
        g = rng.normal(size=(400,2000))
        ma = rng.normal(size=g.shape)+.3*g
        noise = rng.normal(scale=.5,size=(20,400,2000))
        noise += ma
        samples = {}
        with _heldout.seed_noise(SimpleNamespace(seed_mode="nested")):
            for m in (200,400):
                for r in (5,20):
                    job = dict(m=np.arange(m),g=np.arange(r),deep=True,key=(0,"M" if m==400 else "L","I"))
                    samples[m,r] = evaluate(job,noise,g,base)
        # 用四种实算合成输入覆盖全部逻辑键，仅验证代码路径。
        records = [samples[len(x["m"]),len(x["g"])] for x in self.jobs]
        record,tables = assemble(self.lookup,self.jobs,records)
        self.assertEqual(len(tables["repeat"]),3000)
        self.assertEqual(len(tables["leave_one"]),200)
        with tempfile.TemporaryDirectory() as tmp:
            a,b = Path(tmp)/"a",Path(tmp)/"b"
            self.assertEqual(write(a,tables),write(b,tables))
            outcome = independent.rebuild(a,record)
            self.assertEqual(outcome["primary"],record["gate"]["summary"]["decision"])


if __name__=="__main__":
    unittest.main()
