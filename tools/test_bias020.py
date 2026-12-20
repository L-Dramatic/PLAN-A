"""020 合成测试，无训练输出与历史参考依赖。"""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from components020 import beta, candidate, debias, noise, rank_check
from export020 import join, write
from freeze020 import check_plan, expand, sha
from metrics020 import BATCH, KEYS, criteria, gap, primary, scores, verdict
from run020 import checkpoint, select
import summarize020 as audit


def data():
    rows = []
    for method,r,s,b in KEYS:
        d = (1 if r==5 else 0)
        rows.append(dict(method=method, r=r, stream=s, b=b, m=200, R=1.+b/1000, valid=1,
                         C=1.+.1*d, H=1.+(.01 if method=="S" else .5)*d, G=1.-.07*d,
                         L=(1.+.1*d)*198/199, A=1.+.06*d, D=1.-.3*d, theta=1.+.11*d))
    return rows


class TestDesign(unittest.TestCase):
    def setUp(self):
        self.row = np.r_[0, 9, :20, 99:-1:-1, 20:25, 39:24:-1, :300]

    def test_complement(self):
        x = expand(self.row)
        self.assertEqual(len(x),247)
        np.testing.assert_array_equal(x[22:222],np.arange(100,300))
        np.testing.assert_array_equal(x[222:227],np.arange(20,25))
        np.testing.assert_array_equal(x[227:],np.arange(20,40))
        y = np.arange(12000.).reshape(40,300,1)
        g = np.arange(300.)[:,None]
        for r in (5,20):
            a,b = select(x,r,y,g)
            np.testing.assert_array_equal(b,y[20:20+r,100:])
            np.testing.assert_array_equal(a,g[100:])
            z = y.copy()
            z[:20] = z[:,:100] = np.nan
            np.testing.assert_array_equal(b,select(x,r,z,g)[1])

    def test_overlap(self):
        for pos,value in [(122,0),(127,20),(127,1),(23,99)]:
            row = self.row.copy()
            row[pos] = value
            with self.assertRaises(ValueError):
                expand(row)

    def test_wrong_hash(self):
        plan = np.tile(expand(self.row),(200,1))
        pin = sha(plan)
        check_plan(plan,pin)
        plan[9,22:24] = plan[9,23:21:-1]
        with self.assertRaises(ValueError):
            check_plan(plan,pin)

    def test_resume(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            x = expand(self.row)
            checkpoint(root,"lock",x,"S5",lambda:42)
            self.assertEqual(checkpoint(root,"lock",x,"S5",self.fail),42)
            with self.assertRaises(ValueError):
                checkpoint(root,"drift",x,"S5")
            for stage in ["S20","T5"]:
                with self.assertRaises(ValueError):
                    checkpoint(root,"lock",x,stage)
            x[0] = 1
            with self.assertRaises(ValueError):
                checkpoint(root,"lock",x,"S5")
            x[0] = 0
            x[[22,23]] = x[[23,22]]
            with self.assertRaises(ValueError):
                checkpoint(root,"lock",x,"S5")

    def test_rank_both_m(self):
        for m in (100,200):
            g = np.arange(m)[:,None].astype(float)
            y = g.copy()
            y[[0,1]] = y[[1,0]]
            n,k = rank_check(g,y)
            self.assertAlmostEqual(k[0],1-4/(m*(m-1)))
            self.assertAlmostEqual(n[0],1-12/(m*(m*m-1)))
            self.assertAlmostEqual(debias(n,k,m)[0],n[0]+3*(n[0]-k[0])/(m-2))

    def test_wrong_m_r(self):
        for m,r in [(199,5),(200,10),(101,20)]:
            with self.assertRaises(ValueError):
                beta(m,r,.4)
        for r,lam in [(5,10.),(20,4.)]:
            actual = noise(np.array([20.]),np.array([6.]),r)
            self.assertAlmostEqual(actual["lambda"],lam)
            result = candidate(200,r,.2,.21,1.2,.25,lam)
            self.assertAlmostEqual(result["t"],lam/r)
            self.assertAlmostEqual(result["beta_m"],audit.term(200,r,lam/r))

    def test_H_G(self):
        for m in (100,200):
            z = candidate(m,20,.2,.21,1.2,.25,4.)
            self.assertEqual(z["H"]==z["G"],m==100)
            self.assertAlmostEqual(z["G"],audit.bridge(.21,1.2/(1+audit.term(100,20,.2))))
            self.assertAlmostEqual(z["H"],audit.bridge(.21,1.2/(1+audit.term(m,20,.2))))

    def test_negative_and_degenerate(self):
        d = noise(np.array([5.,5.]),np.array([.5,1.]),5)
        self.assertEqual((d["lambda"],d["z_nan"],d["den_nonpos"]),(-10.,1,2))
        for x in (None,-10.,float("inf")):
            z = candidate(200,5,.2,.21,1.2,.25,x)
            self.assertTrue(all(z[k] is None for k in ("t","H","G","D")))
        self.assertIsNone(noise(np.zeros(3),np.zeros(3),5)["lambda"])

    def test_ratio_of_means(self):
        a,b = np.array([2.,6.]),np.array([1.,9.])
        self.assertAlmostEqual(gap(a,b),-.2)
        self.assertNotAlmostEqual(gap(a,b),np.mean(a/b)-1)
        self.assertIsNone(gap(a,b-5))
        self.assertIsNone(gap(a,np.array([1e-12,1e-12])))

    def test_strict_and_secondary(self):
        self.assertEqual(criteria(.01,.01,-.2,200)["passed"],0)
        self.assertEqual(criteria(.1,.01,-.01,200)["passed"],0)
        self.assertEqual(criteria(0.,.01,-.02,200)["passed"],0)
        self.assertIsNone(criteria(.1,.01,-.02,199)["passed"])
        self.assertEqual(verdict([1,0]),"stop")
        self.assertEqual(verdict([None,0]),"incomplete")
        g,_,leaves = primary(data())
        self.assertEqual(g["decision"],"retain")
        self.assertEqual([x["passed"] for x in g["gates"]],[1,1,0,0])
        self.assertEqual(len(leaves),800)

    def test_reference_perturbation(self):
        rows = data()
        raw = [{k:v for k,v in x.items() if k!="R"} for x in rows]
        old = {k:{"R":str(x["R"]+10)} for k,x in zip(KEYS,rows)}
        shifted = join(raw,old)
        self.assertEqual(primary(raw),primary(shifted))
        self.assertEqual(primary(rows),primary(raw))
        self.assertNotEqual(scores(rows),scores(shifted))

    def test_keys_and_missing(self):
        rows = data()
        self.assertEqual(primary(rows),primary(rows[::-1]))
        for z in [rows[:-1],rows+[rows[0]]]:
            with self.assertRaises(ValueError):
                primary(z)
            with self.assertRaises(ValueError):
                audit.index(z,"method r stream b",set(KEYS))
        rows[0]["valid"] = 0
        rows[0]["H"] = None
        self.assertEqual(primary(rows)[0]["decision"],"incomplete")

    def test_sync_leave_flip(self):
        rows = data()
        rows[0]["H"] += 40.
        # 在另一档同一 b 添加扰动，去一时两者均须去掉。
        rows[400]["H"] += 1.
        result,_,leaves = primary(rows)
        self.assertEqual(result["decision"],"stop")
        self.assertEqual(leaves[0]["vs_G_flip"],1)
        self.assertEqual(leaves[0]["passed"],1)
        self.assertAlmostEqual(leaves[0]["g_H"],.01)

    def test_covariance_and_swapped_candidates(self):
        d = dict(m=200,r=5,N=.2,K=.15,rho=.2,theta=.25,F=1.25,amp_mean=1.26,covariance=.001,
                 clip_loss=-.003,R=.21,floor=0,clip=2,fallback=0,invalid_q=0,zero_g=0,zero_v=0,
                 den_tiny=0,den_nonpos=0,z_nan=0,z_inf=0,valid=1,reason="")
        d["lambda"] = 4.
        d["U"] = debias(.2,.15,200)
        d["C"] = audit.bridge(d["U"],1.25)
        d.update(candidate(200,5,.2,d["U"],1.25,d["C"],4.))
        def compare(x,y):
            self.assertAlmostEqual(x,y,places=12)
        audit.validate(d,.21,compare)
        with self.assertRaises(AssertionError):
            audit.validate(dict(d,H=d["G"],G=d["H"]),.21,compare)
        with self.assertRaises(AssertionError):
            audit.validate(dict(d,clip_loss=0.),.21,compare)

    def test_two_exports(self):
        rows = data()
        _,stats,leaves = primary(rows)
        exploration = [dict(method=m,stream=s,gaps={"C":.01}) for m,s in BATCH]
        with tempfile.TemporaryDirectory() as tmp:
            a,b = Path(tmp)/"a",Path(tmp)/"b"
            self.assertEqual(write(a,rows,stats,leaves,exploration),write(b,rows,stats,leaves,exploration))
            for f in a.iterdir():
                self.assertEqual(f.read_bytes(),(b/f.name).read_bytes())


if __name__=="__main__":
    unittest.main()
