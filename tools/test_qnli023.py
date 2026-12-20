"""023 合成闭环、计划、统计与复用测试。测试不读取新库。"""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np

import freeze023 as design
from export023 import write
from metrics023 import gap, margins, mechanism, theta_verdict, verdict, weight
from run023 import assemble, checkpoint, checkpoint_key, evaluate, validate
import summarize023 as independent


class TestCrossBank(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta = design.upstream()
        cls.raw = design.plans()
        cls.lookup,cls.jobs = design.mapping(cls.raw)

    def test_panel_contamination(self):
        x = self.raw[0][0].copy()
        x[202] = self.raw[1][0,2]
        with self.assertRaises(ValueError):
            design.validate(x,x[2:202])

    def test_overlap_and_order(self):
        for i,j in ((402,407),(202,302),(405,404)):
            x = self.raw[0][0].copy()
            x[i] = x[j]
            with self.assertRaises(ValueError):
                design.validate(x,x[2:202])

    def test_cross_b_reuse(self):
        for a in range(2):
            uid = self.lookup[a,0,"M","J"]
            self.assertEqual(self.lookup[a,199,"M","J"],uid)
            self.assertEqual(self.jobs[uid]["uses"],200)
            self.assertTrue(self.jobs[uid]["deep"])
        self.assertEqual(sum(x["uses"] for x in self.jobs),6000)
        self.assertEqual(sum(x["deep"] for x in self.jobs),58)
        self.assertEqual(len(self.jobs),5557)

    def test_duplicate(self):
        row = dict(a="0",b="1")
        with self.assertRaises(ValueError):
            independent.index([row,row],"a b",[(0,1)])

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
            key = self.lookup[0,0,"M","J"]
            row,stage = checkpoint_key(key,self.jobs[key])
            checkpoint(root,"input",row,stage,lambda:7)
            self.assertEqual(checkpoint(root,"input",row,stage,self.fail),7)
            with self.assertRaises(ValueError):
                checkpoint(root,"wrong",row,stage)
            row[-1] -= 1
            with self.assertRaises(ValueError):
                checkpoint(root,"input",row,stage)

    def test_strict_C(self):
        ok = margins(2.,1.)
        self.assertEqual(verdict([ok,ok]),"retain")
        for x,y in [(1.5,1.),(2.5,1.),(0.,0.),(-2.,-1.)]:
            self.assertEqual(verdict([ok,margins(x,y)]),"stop")
        self.assertEqual(verdict([ok,margins(None,1.)]),"incomplete")
        self.assertIsNone(margins(2e-13,1e-13)["factor"])
        self.assertIsNone(gap(np.array([1.]),np.array([1e-12])))

    def test_strict_theta(self):
        ok = mechanism(1.,0.,1.)
        self.assertEqual(theta_verdict([ok,ok]),"hit")
        for v in (.5,1.5,0.,-1.):
            self.assertEqual(theta_verdict([ok,mechanism(v,0.,1.)]),"miss")
        self.assertEqual(theta_verdict([ok,mechanism(None,0.,1.)]),"untested")
        self.assertIsNone(weight(dict(fallback=1,rho=0.,U=.1)))

    def test_forecasts(self):
        q = self.meta["predictions"]["qnli"]
        self.assertAlmostEqual(q["p"],.0077819141,places=10)
        self.assertAlmostEqual(self.meta["predictions"]["cifar10"]["p"],.341530,places=6)

    def test_ratio_order(self):
        x,y = np.array([2.,5.]),np.array([1.,9.])
        self.assertAlmostEqual(gap(x,y),-30.)
        self.assertNotAlmostEqual(gap(x,y),100*((x/y).mean()-1))

    def test_synthetic_pipeline(self):
        import _heldout
        import _rmse_corrected as base
        rng = np.random.default_rng(23)
        g = rng.normal(size=(200,2000))
        ma = rng.normal(size=g.shape)+.3*g
        noise = rng.normal(scale=.5,size=(20,200,2000))
        noise += ma
        samples = {}
        with _heldout.seed_noise(SimpleNamespace(seed_mode="nested")):
            for m in (100,200):
                for r in (5,20):
                    job = dict(m=np.arange(m),g=np.arange(r),deep=True)
                    samples[m,r] = evaluate(job,noise,g,base)
        # 用四种实算合成输入覆盖全部逻辑键，仅验证代码路径。
        records = [samples[len(x["m"]),len(x["g"])] for x in self.jobs]
        p = self.meta["predictions"]["qnli"]["p"]
        record,tables = assemble(self.lookup,self.jobs,records,p)
        self.assertEqual(len(tables["repeat"]),6000)
        self.assertEqual(len(tables["leave_one"]),400)
        with tempfile.TemporaryDirectory() as tmp:
            a,b = Path(tmp)/"a",Path(tmp)/"b"
            self.assertEqual(write(a,tables),write(b,tables))
            outcome = independent.rebuild(a,record,p)
            self.assertEqual(outcome["primary"],record["gate"]["primary"])


if __name__=="__main__":
    unittest.main()
