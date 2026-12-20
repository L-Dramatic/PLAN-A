"""022 合成测试。只测试切片和统计，不读取真实训练输出。"""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from components020 import candidate, debias, rank_check
from freeze022 import GROUPS, KEYS, STAGES, expand, split, validate
from metrics022 import diagnostics, gap, margins, pair, primary, verdict
from run022 import checkpoint, select
import summarize022 as public


def fixture():
    items = {}
    for s,b in KEYS:
        for p,k in STAGES:
            y = {"M":1., "L":1., "Rhalf":3.}[p]
            d = {"M":.01, "L":.02, "Rhalf":.06}[p] if k!="J" else 0.
            x = (y+d)*(1+b/10)
            items[s,b,p,k] = dict(**{v:x for v in public.SCORES},floor=0,clip=0)
    return items


class TestPanel(unittest.TestCase):
    def setUp(self):
        self.old = np.r_[0,12,:20,100:300,20:40,20:40,25:30]
        self.row = expand(self.old)

    def test_coverage(self):
        validate(self.row,self.old)
        panels,g = split(self.row)
        self.assertEqual(len(set(panels["L"])&set(panels["Rhalf"])),0)
        self.assertEqual(len(g["J"]),20)
        self.assertNotIn("swap",g)

    def test_wrong_halves(self):
        row = self.row.copy()
        row[267:] = self.row[267:].reshape(2,-1)[::-1].ravel()
        with self.assertRaises(ValueError):
            validate(row,self.old)
        row[267:367] = row[367:]
        with self.assertRaises(ValueError):
            validate(row,self.old)

    def test_wrong_J(self):
        row = self.row.copy()
        row[242] = 3
        with self.assertRaises(ValueError):
            validate(row,row[:267])
        row = self.row.copy()
        row[227] = row[222]
        with self.assertRaises(ValueError):
            validate(row,row[:267])

    def test_cross_stream_and_b(self):
        for idx in (0,1):
            row = self.row.copy()
            row[idx] += 1
            with self.assertRaises(ValueError):
                validate(row,row[:267])

    def test_slice_order(self):
        y = np.arange(12000).reshape(40,300,1)
        x = np.arange(300).reshape(300,1)
        for p,k in STAGES:
            a,b = select(self.row,p,k,y,x)
            panels,g = split(self.row)
            np.testing.assert_array_equal(a,x[panels[p]])
            np.testing.assert_array_equal(b,y[g[k]][:,panels[p]])

    def test_m_and_r(self):
        for m in (100,200):
            g = np.arange(m)[:,None].astype(float)
            y = g.copy()
            y[[1,2]] = y[[2,1]]
            n,k = rank_check(g,y)
            self.assertAlmostEqual(k[0],1-4/(m*(m-1)))
            self.assertAlmostEqual(debias(n,k,m)[0],n[0]+3*(n[0]-k[0])/(m-2))
            for r in (5,20):
                x = candidate(m,r,.1,.11,1.2,.13,4.)
                t = 4/r
                self.assertAlmostEqual(x["beta_m"],t*(2+3*t)/(4*(m-1))+3*t*t/(4*m*(r-1)))

    def test_sign_and_strict(self):
        ok = margins(2.,1.)
        self.assertEqual(verdict([ok,ok]),"retain")
        for a,b in [(1.5,1.),(2.5,1.),(0.,0.),(-2.,-1.),(3.,1.),(1.,1.)]:
            self.assertEqual(verdict([ok,margins(a,b)]),"stop")
        self.assertIsNone(margins(.2,1e-12)["factor"])
        self.assertEqual(verdict([ok,margins(None,.1)]),"incomplete")

    def test_order(self):
        items = fixture()
        for k in GROUPS[:-1]:
            items[0,0,"L",k]["C"] = 1.5
            items[0,0,"Rhalf",k]["C"] = 3.3
        x,y,_,_ = pair(items,0,100,"C")
        self.assertAlmostEqual(x[0],2.4)
        self.assertAlmostEqual(y[0],2.)
        self.assertNotAlmostEqual(100*(x[0]/y[0]-1),30.)
        self.assertNotAlmostEqual(gap(x,y),100*(x/y-1).mean())
        self.assertAlmostEqual(gap(x,y),public.gap([public.pair(items,0,b,100,"C") for b in range(200)]))

    def test_any_lower_and_clean(self):
        items = fixture()
        items[0,0,"L","I"].update(C=.8,floor=1)
        items[0,0,"Rhalf","I"]["C"] = 3.3
        *_,below,clean = pair(items,0,100,"C")
        self.assertFalse(below[0])
        self.assertFalse(clean[0])
        items[0,0,"Rhalf","I"]["C"] = 3.1
        self.assertTrue(pair(items,0,100,"C")[2][0])

    def test_missing_group_and_auxiliary(self):
        items = fixture()
        items[0,2,"L","B2"]["H"] = None
        self.assertEqual(primary(items)[0]["decision"],"retain")
        self.assertEqual(next(z for z in diagnostics(items) if z["score"]=="H")["n"],199)
        del items[1,17,"M","B2"]
        self.assertEqual(primary(items)[0]["decision"],"incomplete")
        self.assertIsNone(gap(np.ones(2),np.array([1e-12,1e-12])))

    def test_synchronized(self):
        items = fixture()
        for s in (0,1):
            for p,k in STAGES:
                if k=="J":
                    items[s,9,p,k]["C"] = 500.
        full,leaves = primary(items)
        self.assertEqual(full["decision"],"stop")
        for x in leaves[18:20]:
            self.assertEqual(x["omit_b"],9)
            self.assertEqual(x["decision"],"retain")
            self.assertAlmostEqual(x["factor"],2.)

    def test_duplicate(self):
        x = dict(stream="0",b="1",panel="M",group="J")
        with self.assertRaises(ValueError):
            public.index([x,x],"stream b panel group",[(0,1,"M","J")])

    def test_bound_checkpoint(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            row = self.row.copy()
            checkpoint(root,"lock",row,"L_B2",lambda:42)
            self.assertEqual(checkpoint(root,"lock",row,"L_B2",self.fail),42)
            for stage in ("L_B1","Rhalf_B2","M_B2"):
                with self.assertRaises(ValueError):
                    checkpoint(root,"lock",row,stage)
            with self.assertRaises(ValueError):
                checkpoint(root,"other",row,"L_B2")
            row[267] += 1
            with self.assertRaises(ValueError):
                checkpoint(root,"lock",row,"L_B2")


if __name__=="__main__":
    unittest.main()
