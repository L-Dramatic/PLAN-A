"""非正式参数验收。常规测试不使用正式模拟流。"""
import inspect
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from audit025 import M, NOISE, T, direct
from export025 import write
from metrics025 import estimate, judge, overall, tables
from run025 import checkpoint
from score025 import score
from sim025 import common, draw, evaluate, losses, predictions
from summarize025 import rebuild


class TruthTests(unittest.TestCase):
    def test_raw(self):
        out = {}
        for r in (5,20):
            for j,lam in enumerate((0.,NOISE)):
                _,err = direct(r,lam,64,[2502,r,j],True)
                out[f"{r}_{j}"] = err
        print(json.dumps(out))

    def test_streams_and_df(self):
        prefix = [2503,1,2,M,7]
        z = common(prefix,M,100)
        rng = np.random.default_rng(prefix+[0])
        for u,v in zip(z,(rng.chisquare(30,100),rng.standard_normal(100),rng.chisquare(29,100))):
            np.testing.assert_array_equal(u,v)
        for r in (5,20):
            a,_,_,h = draw(prefix,M,T,NOISE,r,z)
            df = M*(r-1)
            np.testing.assert_array_equal(h,NOISE*np.random.default_rng(prefix+[r]).chisquare(df,100)/df)
            np.testing.assert_array_equal(a,z[0]/30)
        self.assertFalse(np.array_equal(common(prefix[:-1]+[8],M,100)[0],z[0]))

    def test_floor_clip(self):
        a = np.ones(4)
        b = np.array([.2,.8,-.9,.5])
        h = np.array([4.,4.,6.,0.])
        scores,clips,floor,bad = score(a,b,a,h,M,5)
        np.testing.assert_allclose(scores["T"],[.4,1.,-1.,.5])
        self.assertEqual((clips["T"],floor,bad),(2,3,1))
        self.assertLess(scores["T_beta"][1],1.)
        with self.assertRaises(ValueError):
            score(a,b,a,-h,M,5)

    def test_isolation(self):
        self.assertEqual(list(inspect.signature(score).parameters),"A B V H m r".split())
        stats = draw([2504],M,T,NOISE,5,common([2504],M,12))
        both = score(*stats,M,5)[0]
        single = score(*(x[:1] for x in stats),M,5)[0]
        for k,v in both.items():
            self.assertEqual(v[0],single[k][0])
        self.assertEqual(set(score(*stats,M,20)[0]),{"T"})

    def test_zero_noise(self):
        for r in (5,20):
            stats = draw([2505],M,T,0.,r,common([2505],M,2000))
            row = evaluate(M,r,T,stats)
            if r==5:
                self.assertEqual(row["T_mse1"],row["T_beta_mse1"])
                self.assertEqual(row["T_J_mse2000"],row["T_F_mse2000"])

    def test_raw_loss(self):
        x = np.tile([-.5,.5],2000)
        self.assertTrue((losses({"v":x},0.,2000)["v"]==0).all())
        self.assertTrue((losses({"v":x},0.,1)["v"]==.25).all())
        stats = draw([2506],M,T,NOISE,5,common([2506],M,4000))
        z = evaluate(M,5,T,stats)
        raw = score(*stats,M,5)[0]["T"]
        self.assertAlmostEqual(z["T_mse1"],np.mean((raw-T)**2))
        self.assertAlmostEqual(z["T_mse2000"],np.mean((raw.reshape(2,-1).mean(1)-T)**2))
        self.assertNotAlmostEqual(z["e"],z["naive"])

    def test_opposite(self):
        for sign in (-1,1):
            z = dict(main=1,p=sign*.2,a=sign*.5,d=-sign*.3)
            self.assertEqual(estimate(z,np.full(64,z["p"]))["status"],"retain")
            self.assertEqual(estimate(z,np.zeros(64))["status"],"stop")

    def test_boundary(self):
        for x in (-3.,0.,3.):
            self.assertEqual(judge([x,4.],1.),"unresolved")
        self.assertEqual(judge([-3.01,0.],1.),"stop")
        self.assertEqual(judge([3.01],1.),"retain")
        self.assertEqual(judge([float("nan")],1.),"incomplete")
        self.assertEqual(overall(["stop"]*3),"incomplete")
        with self.assertRaises(ValueError):
            tables(predictions(),[])

    def test_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            key = (0,1,M,0)
            first = checkpoint(root,"pin",key,lambda *args:[1,2])
            self.assertEqual(checkpoint(root,"pin",key,self.fail),first)
            with self.assertRaises(ValueError):
                checkpoint(root,"other",key)
            with self.assertRaises(ValueError):
                checkpoint(root,"pin",(0,1,M,1))
            f = next(root.glob("*.json"))
            f.write_text(f.read_text().replace("pin","forged"))
            with self.assertRaises(ValueError):
                checkpoint(root,"pin",key)

    def test_rebuild_mock(self):
        # 人工固定的占位汇总，仅测试表的完整性、去一与独立重建。
        templates = {}
        for r in (5,20):
            stats = draw([2507],M,T,0.,r,common([2507],M,4000))
            templates[r] = evaluate(M,r,T,stats)
            templates[r]["n"] = 64000
        preds = predictions()
        rows = [dict(templates[z["r"]],**{k:z[k] for k in ("i","j","m","r")},b=b)
                for z in preds for b in range(64)]
        gate,tab = tables(preds,rows)
        with tempfile.TemporaryDirectory() as tmp:
            write(Path(tmp),tab)
            result = rebuild(Path(tmp),dict(predictions=preds))
            self.assertEqual(gate,result["gate"])


if __name__=="__main__":
    unittest.main()
