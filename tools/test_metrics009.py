"""离线测试，不依赖官方权重或真值文件。"""
from itertools import permutations, product
import unittest

import numpy as np

from closeout009 import decompose
from metrics009 import (decide, diagnostics, distances, independent, pearson,
                        permutation, reduction, restrict, standard, valid)


class Tests(unittest.TestCase):
    def test_permutation(self):
        v = np.array([2., 0., 3., 1.], np.float32)
        k = permutation(v, 4)
        np.testing.assert_array_equal(v[k], np.arange(4))
        a = np.arange(12).reshape(4, 3)
        np.testing.assert_array_equal(a[k][v.astype(int)], a)
        for bad in ([1, 2, 3], [0, 0, 1, 3], [0., 1., 2., 3.1], [0, 1, 2, np.nan],
                    [0, 1, 2, np.inf], [-1, 0, 1, 2], [0, 1, 2, 4], [[0, 1, 2, 3]]):
            with self.assertRaises(ValueError):
                permutation(bad, 4)

    def test_restrict(self):
        import torch
        x = torch.arange(2000, dtype=torch.float32).reshape(4, 500)
        ids = np.r_[0:150, 351:500]
        a = restrict(x, ids, (4, 500))
        x[:, 150:351] = torch.nan
        self.assertTrue(torch.equal(a, restrict(x, ids, (4, 500))))
        with self.assertRaises(ValueError):
            restrict(x, ids[::-1], (4, 500))
        with self.assertRaises(ValueError):
            restrict(x, ids, (4, 499))

    def test_pearson_ties_and_nonfinite(self):
        v = np.array([1., 1., 2., 3.])
        a = np.column_stack([v, v, v, v])
        b = np.column_stack([v+1, -v, v*0, [0, 1, np.nan, 2]])
        r = pearson(a, b)
        np.testing.assert_allclose(r[:2], [1, -1])
        self.assertTrue(np.isnan(r[2:]).all())
        np.testing.assert_array_equal(valid(b), [True, True, False, False])
        diag = diagnostics(b)
        self.assertEqual((diag["constant"], diag["nonfinite"]), (1, 1))
        self.assertEqual(standard(a)[0, 0], standard(a)[1, 0])
        self.assertAlmostEqual(standard(a)[:, 0].std(ddof=1), 1.)

    def test_exact_enumeration(self):
        for labs in ([0, 0, 1], [0, 0, 0, 0], [0, 1, 2, 0, 1], [0, 0, 1, 1, 1, 2]):
            n, y = len(labs), np.array(labs)
            x = np.arange(n*3, dtype=float).reshape(n, 3)**2
            groups = [np.flatnonzero(y == c) for c in np.unique(y)]
            options = []
            for picks in product(*(permutations(g) for g in groups)):
                order = np.arange(n)
                for g, choice in zip(groups, picks):
                    order[g] = choice
                options.append(x[order])
            a = np.stack(options)
            for h in range(1, n):
                observed, ref, _ = distances(x, y, h, n)
                exact = ((a[:, :-h]-a[:, h:])**2).mean((0, 1))
                np.testing.assert_allclose(ref[0], exact, atol=1e-12)
                np.testing.assert_allclose(independent(x, y, h, n)[:, 0],
                                           [observed.mean(), exact.mean()])

    def test_blocks_and_lags(self):
        x = np.array([0, 1, 2, 100, 101, 102])[:, None]
        y = np.zeros(6, int)
        for h in (1, 2):
            d, e, eq = distances(x, y, h, 3)
            self.assertTrue((d == h*h).all())
            self.assertEqual(eq, 2*(3-h))
            np.testing.assert_allclose(e, 2)
        with self.assertRaises(ValueError):
            distances(x, y, 3, 3)

    def test_directions(self):
        y = np.array([0, 1, 1, 0, 0, 1])
        x = y[:, None].astype(float)
        def ratio(a, lab):
            d, e, _ = distances(a, lab, width=6)
            return reduction(d.mean(), e.mean())
        self.assertEqual(ratio(x, y), 0)
        self.assertIsNone(ratio(x*0, y))
        trend = np.arange(6.)[:, None]
        for rank in (True, False):
            r = ratio(standard(trend, rank), y*0)
            self.assertGreater(r, 0)
            self.assertAlmostEqual(r, ratio(standard(3-2*trend, rank), y*0))
        self.assertLess(ratio((trend % 2), y*0), 0)

    def test_decomposition(self):
        u = np.arange(5.)
        x = np.stack([u, 2*u, u*0, u*0], axis=1)
        y = np.stack([u, -u, u, u], axis=1)
        masks = np.array([True, False, True, False])
        rows, v = decompose(x, y, np.array([5., -10., 0., 0.]), masks)
        self.assertAlmostEqual(v["gap"], v["scale"]+v["association"])
        self.assertEqual([r["n_r"] for r in rows], [1, 1])
        rows, v = decompose(x*0, y, np.zeros(4), masks)
        self.assertIsNone(rows[0]["R"])
        self.assertIsNone(v["scale"])

    def test_strict_gate(self):
        rows = [dict(source=k, A=a, h=1, n_A=1, omissions=20, median_A=.01, nonpositive=0)
                for k, a in zip(("loo_rank", "pixels", "score_rank", "loo_shared", "score_shared"),
                                (.1, 0., .02, .11, .08))]
        self.assertTrue(all(decide(rows)["passed"].values()))
        rows[0]["nonpositive"] = 1
        self.assertEqual(decide(rows)["status"], "停止该线索")
        rows[0]["h"] = 2
        self.assertEqual(decide(rows)["status"], "待定")
