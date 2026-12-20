"""021 合成设计与统计测试，不读训练库。"""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from freeze021 import expand, split, validate, GROUPS
from metrics021 import KEYS, changes, classify, contrast, diagnostics, exchange, primary, ratio
from run021 import checkpoint, select
import summarize021 as independent


def fake():
    rows = {}
    for a,b in KEYS:
        for stage in GROUPS:
            scale = {"I":1+a*.2, "J":1., "swap":1.1-a*.1, "B1":.99,"B2":1.05,"B3":.98}[stage]
            v = (a+1)*(1+b/500)*scale
            rows[a,b,stage] = dict(C=v,N=.8*v,H=.95*v,G=.9*v,valid=1)
    return rows


class TestSwap(unittest.TestCase):
    def setUp(self):
        self.x = np.r_[0,10,:20,99:-1:-1,20:40,:300]
        self.y = np.r_[1,10,:20,100:200,25:30,20:25,30:40,:300]
        self.row = expand(self.x,self.y)

    def test_shifted_b(self):
        self.y[1] = 11
        with self.assertRaises(ValueError):
            expand(self.x,self.y)

    def test_J(self):
        self.y[[2,122]] = self.y[[122,2]]
        with self.assertRaises(ValueError):
            expand(self.x,self.y)

    def test_M(self):
        self.row[[22,23]] = self.row[[23,22]]
        with self.assertRaises(ValueError):
            validate(self.row,self.x[22:122])

    def test_blocks(self):
        self.row[227] = self.row[222]
        with self.assertRaises(ValueError):
            validate(self.row,self.x[22:122])

    def test_swap_overlap_allowed(self):
        m,g = split(expand(self.x,np.r_[1,self.x[1:]]))
        np.testing.assert_array_equal(g["I"],g["swap"])
        np.testing.assert_array_equal(m,np.arange(100,300))

    def test_slice(self):
        v = np.arange(12000).reshape(40,300,1)
        g = np.arange(300)[:,None]
        pred,y = select(self.row,"swap",v,g)
        np.testing.assert_array_equal(pred,g[100:])
        np.testing.assert_array_equal(y,v[25:30,100:])
        self.assertEqual(split(self.row)[1]["B1"].tolist(),list(range(25,30)))

    def test_fixed_denominator(self):
        data = fake()
        actual = exchange(data,"C")
        self.assertAlmostEqual(actual["g01"],10.)
        self.assertAlmostEqual(actual["g10"],0.)
        for b in range(200):
            data[0,b,"J"],data[1,b,"J"] = data[1,b,"J"],data[0,b,"J"]
        swapped = exchange(data,"C")
        self.assertAlmostEqual(swapped["g01"],-45.)
        self.assertEqual(classify(swapped,[0.,20.]),"incomplete")

    def test_ratio(self):
        self.assertAlmostEqual(ratio(np.array([2.,6.]),np.array([1.,9.])), -20.)
        self.assertIsNone(ratio(np.array([1.]),np.array([1e-12])))

    def test_direction(self):
        z = contrast(1.,5.,3.,6.)
        self.assertEqual(classify(z),"retain")
        self.assertEqual(z["interaction"],-1.)
        self.assertEqual(z["seed"],3.5)
        self.assertEqual(z["subset"],1.5)
        for args in [(0,1,2,3),(0,-1,-2,1),(0,2,1,-1)]:
            self.assertEqual(classify(contrast(*args)),"stop")

    def test_strict(self):
        for args in [(1,1,0,2),(0,1,0,0),(0,1,1,2)]:
            self.assertEqual(classify(contrast(*args)),"stop")
        self.assertEqual(classify(contrast(None,2,1,2)),"incomplete")

    def test_missing(self):
        items = fake()
        del items[1,4,"swap"]
        self.assertEqual(classify(exchange(items,"C")),"incomplete")
        items[0,3,"I"]["valid"] = 0
        self.assertEqual(exchange(items,"C")["n00"],199)

    def test_synchronous(self):
        items = fake()
        for a in (0,1):
            items[a,5,"swap"]["C"] = 100.
            items[a,5,"J"]["C"] = 31.
        main,leaves = primary(items,[0.,20.])
        self.assertEqual(main["decision"],"incomplete")
        self.assertEqual(leaves[5]["decision"],"retain")
        self.assertAlmostEqual(leaves[5]["g01"],10.)
        self.assertAlmostEqual(leaves[5]["g10"],0.)

    def test_blocks_and_counterexamples(self):
        items = fake()
        stats,delta,cov = diagnostics(items)
        self.assertAlmostEqual(stats[0]["block0"],.5)
        self.assertEqual([s["positive"] for s in delta],[200,200])
        self.assertAlmostEqual(cov[0]["trace"]*cov[0]["ratio"],16*cov[0]["var_mean"])
        items[1,7,"swap"]["C"] = 8.
        self.assertEqual(changes(items)[1]["negative"],1)
        self.assertEqual(changes(items)[1]["min_b"],7)
        other = independent.cells(items,"C",range(200))
        for k,x in exchange(items,"C").items():
            self.assertAlmostEqual(x,other[k],places=12)

    def test_duplicate(self):
        x = dict(stream="0",b="1",stage="I")
        with self.assertRaises(ValueError):
            independent.index([x,x],"stream b stage",[(0,1,"I")])

    def test_checkpoint_binding(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            checkpoint(p,"abc",self.row,"swap",lambda:9)
            self.assertEqual(checkpoint(p,"abc",self.row,"swap",self.fail),9)
            with self.assertRaises(ValueError):
                checkpoint(p,"abc",self.row,"B1")
            with self.assertRaises(ValueError):
                checkpoint(p,"def",self.row,"swap")
            self.row[[262,263]] = self.row[[263,262]]
            with self.assertRaises(ValueError):
                checkpoint(p,"abc",self.row,"swap")


if __name__=="__main__":
    unittest.main()
