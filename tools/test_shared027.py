"""仅合成矩阵与计划摘要。直接运行成功后记录脚本版本。"""
from itertools import combinations
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from evaluate027 import write
from freeze027 import OUT,PIN,confirm,plan,scripts,sha
from metrics027 import assess,combine,compare,decision,gaps,gate,truth
from predict027 import checkpoint,collect,one,select,shared,validate
from summarize027 import rebuild


def synthetic():
    g = np.random.default_rng(44)
    xs = {i:g.normal(size=(7,8)) for i in "SEP"}
    y = g.normal(size=(4,7,8))
    rows = np.array([np.r_[b,g.integers(7,size=9),g.integers(4,size=45)] for b in range(16)],dtype="<i8")
    return xs,y,rows


class Shared(unittest.TestCase):
    def test_replacement(self):
        a = plan()
        self.assertEqual(sha(a),PIN)
        xs,y,rows = synthetic()
        row = rows[0]
        xb,yb = select(xs,y,row,9)
        self.assertLess(len(set(row[1:10])),9)
        for j,s in enumerate(row[1:10]):
            for i in xs:
                np.testing.assert_array_equal(xb[i][j],xs[i][s])
            for k in range(5):
                np.testing.assert_array_equal(yb[j,k],y[row[10+j*5+k],s])
        self.assertTrue(any(row[1+i]==row[1+j] and not np.array_equal(yb[i],yb[j])
                            for i,j in combinations(range(9),2)))

    def test_isolation(self):
        xs,y,r = synthetic()
        full = shared(xs,y,r[0],9,16)[0]
        for j,i in enumerate(xs):
            alone = shared({i:xs[i]},y,r[0],9,16)[0]
            np.testing.assert_array_equal(full[j],alone[0])

    def test_mismatch(self):
        a = dict(dataset="cifar10",train_idx=[1,2],query_idx=[3,4])
        pool = SimpleNamespace(**a)
        x = np.ones((300,2000))
        t = SimpleNamespace(**a,method="ekfac",inner="single-member",e_features=1,R_tda=30,
                            subsets_sha16="mock",M=300,Q=2000,g=x[None])
        validate("E",pool,t,x,"mock")
        for key,bad in (("query_idx",[4,3]),("train_idx",[2,1]),("subsets_sha16","bad"),("R_tda",1)):
            with patch.object(t,key,bad),self.assertRaises(ValueError):
                validate("E",pool,t,x,"mock")

    def test_direct_clips_floor(self):
        g = np.random.default_rng(0)
        x,y = g.normal(size=(8,30)),g.normal(size=(8,5,30))
        _,r = one(x,y,y.mean(1),y.var(1,ddof=1),0,True)
        self.assertLess(max(r["audit"].values()),1e-12)
        self.assertTrue(min(r["nonpos"],r["floor"],r["clip"]["T"],r["clip"]["T_JK"],
                            r["excess_max"],r["drop_clip"],r["drop_nonpos"],r["drop_floor"])>0)

    def test_zero_noise_variance(self):
        xs,y,r = synthetic()
        x = xs["S"]
        z = y[0]
        h = np.zeros_like(z)
        rep = np.repeat(z[:,None],5,axis=1)
        v,_ = one(x,rep,z,h,1,True)
        np.testing.assert_array_equal(v[1],v[-1])
        np.testing.assert_array_equal(v[0],v[2])
        for a,b in ((np.ones_like(x),z),(x,np.ones_like(z)),(x,np.eye(7,8))):
            with self.assertRaises(ValueError):
                one(a,rep,b,h,1,False)

    def test_gaps(self):
        z,_,_ = synthetic()
        g = gaps(z)
        shift = np.arange(7)[:,None]
        np.testing.assert_allclose(g,gaps({i:v+shift for i,v in z.items()}))
        a = np.stack(list(z.values()))
        np.testing.assert_allclose(np.mean(a*a,0),a.mean(0)**2+g/3)

    def test_threshold_and_se(self):
        for a,b in ((0,1),(-1,0),(0,0)):
            self.assertEqual(gate(a,b),"insufficient")
        self.assertEqual(combine(["retain","stop","incomplete"]),"incomplete")
        loss = np.zeros((16,6))
        loss[::2,-1] = 1.
        t = compare("S",loss)[0]
        self.assertAlmostEqual(t["se"],loss[:,-1].std(ddof=1)/4)
        self.assertEqual(t["pct"],"NA")
        self.assertEqual(decision(dict(S=loss,E=loss))[0]["primary"],"stop")
        self.assertEqual(decision(dict(S=loss,P=loss))[0]["primary"],"incomplete")

    def test_query_subsets(self):
        x = np.arange(6.)-2
        for k in range(1,7):
            expected = np.mean([np.mean(a)**2 for a in combinations(x,k)])
            self.assertAlmostEqual(expected,x.mean()**2+(6-k)/(5*k)*x.var())

    def test_checkpoint_rebuild(self):
        xs,y,rows = synthetic()
        receipt = dict(shape=list(y.shape),available=list(xs),lock="test")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for b in range(0,16,4):
                checkpoint(root,receipt,rows[b:b+4],16,xs,y,9)
            with self.assertRaises(ValueError):
                checkpoint(root,dict(receipt,lock="bad"),rows[:4],16,m=9)
            bad = rows[:4].copy()
            bad[1,3] += 1
            with self.assertRaises(ValueError):
                checkpoint(root,receipt,bad,16,m=9)
            with patch("predict027.score",side_effect=AssertionError):
                v,items,_ = collect(root,receipt,rows,4,9)
            target,info = truth(xs,y)
            rec,tables = assess(v,items,target,4)
            with self.assertRaises(ValueError):
                assess(v,items[:-1],target,4)
            a,b = root/"a",root/"b"
            self.assertEqual(write(a,tables),write(b,tables))
            before = {p:p.read_bytes() for p in a.iterdir()}
            r = rebuild(a,dict(rec,target=info),dict(B=16,chunk=4,m=9,Q=8))
            self.assertEqual(r["verdicts"],rec["verdicts"])
            self.assertEqual(before,{p:p.read_bytes() for p in a.iterdir()})
            with (root/"pred_0000.npy").open("ab") as f:
                f.write(b"corrupt")
            with self.assertRaises(ValueError):
                collect(root,receipt,rows,4,9)


if __name__=="__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Shared)
    tests = [t._testMethodName for t in suite]
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    OUT.mkdir(exist_ok=True,parents=True)
    confirm(OUT/"tests.json",dict(scripts=scripts(),passed=tests))
