"""013 合成与旧公开表回归。无训练。"""
import unittest

import numpy as np
from digits013 import components, weighted
from export_pair_supplement import baseline
from metrics013 import (aggregate_pairs, concentration, pair_tensor, score, selectors,
                        split_stats, splits)
from summarize013 import TAGS, gate, public_baseline
from verify013 import cross_score, cross_swaps


class OfflineTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(13013)
        self.g = self.rng.normal(size=(2, 12, 9))

    def test_symmetries(self):
        g = self.g
        r, b, *_ = score(g, 6)
        self.assertEqual(score(np.stack([g[0], g[0]]), 6)[0]["B"], 0)
        self.assertAlmostEqual(score(g[::-1], 6)[0]["B"], -r["B"])
        self.assertAlmostEqual(score(-g, 6)[0]["B"], r["B"])
        self.assertAlmostEqual((r["B_score_C"]+r["B_score_F"])/2, r["B"])
        self.assertLess(cross_score(g, r, b), 1e-12)

    def test_zero_and_ties(self):
        g = np.zeros((2, 12, 3))
        a = np.array([[1., 1., 1.], [-1., -1., -1.]])/np.sqrt(2)
        row, bt, *_ = score(g, 6, (np.ones((2, 12, 2, 3)), a, -a))
        self.assertEqual((row["B"], row["both_tie_rate"], row["constant_F"]), (0., 1., 924*3))
        self.assertEqual(concentration(bt)["to_offset_net"], 0)
        g[1] = 2.
        r = score(g, 6)[0]
        self.assertEqual((r["one_tie_rate"], r["B"]), (1., .5))
        g[0] = -2.
        self.assertEqual(score(g, 6)[0]["B"], 0)
        with self.assertRaises(ValueError):
            score(g*np.nan, 6)

    def test_complements(self):
        for n, count in ((12, 924), (11, 462)):
            mask = selectors(n, 6)
            self.assertEqual(len(np.unique(mask, axis=0)), count)
            self.assertTrue((mask.sum(1) == 6).all())
            self.assertFalse((mask & ~mask).any())
            self.assertTrue(((~mask).sum(1) == n-6).all())
        m = selectors(12, 6)
        np.testing.assert_array_equal(m, ~m[::-1])
        for k in (1, 3, 6):
            r, bt, *_ = score(self.g[:, :-1], k)
            self.assertLess(cross_score(self.g[:, :-1], r, bt), 1e-12)

    def test_midpoint(self):
        values = self.rng.normal(size=(2, 462, 2))
        values[0, 0] = [0., 1.]
        values[1, 1] = [0., 0.]
        row = split_stats(values)
        self.assertEqual((row["C_one_tie"], row["F_both_tie"]), (1, 1))
        self.assertEqual(row["midpoint"]+row["half_gap"], row["C_opposite"]-row["F_opposite"])
        halves = self.rng.normal(size=(2, 924, 9))
        halves[0, -1, 2] = np.nan
        rows = splits(halves, self.g)
        self.assertEqual([r["targets"] for r in rows], [8, 8])

    def test_pairs(self):
        rows = [dict(layout=l, r=i, s=j, half_sq_G=((x[i]-x[j])**2).mean()/2,
                     half_sq_d=((x[i]-x[j])**2).mean()/8)
                for l,x in zip("CF", self.g) for i in range(12) for j in range(i+1, 12)]
        for n in (2, 6, 8, 11, 12):
            mask, x = aggregate_pairs(pair_tensor(rows), n)
            var = np.array([self.g[:, m].var(1, ddof=1).mean(1) for m in mask])
            np.testing.assert_allclose(x[:, 0], var)
            np.testing.assert_allclose(x[:, 1], var/4)

    def test_swaps_and_weights(self):
        u = self.rng.normal(size=(2, 12, 20, 7))
        u -= u.mean(2, keepdims=True)
        u /= np.linalg.norm(u, axis=2, keepdims=True)
        v = self.rng.normal(size=(20, 7))
        v -= v.mean(0)
        labels = np.arange(20) % 10
        parts = components(u, v, labels)
        self.assertLess(cross_swaps(u, v, labels, parts), 1e-11)
        x = parts[2, 0]
        rows = [dict(n=len(z), value=z.mean()) for z in (x[:2], x[2:])]
        self.assertAlmostEqual(weighted(rows, "value", "n"), x.mean())

    def test_public_regression(self):
        for t in TAGS:
            public_baseline(t, baseline(t))

    def test_strict_gate(self):
        row = dict(B=1., B_score_C=1., B_score_F=1., m=6)
        omit = [dict(row, omit=i) for i in range(12)]
        self.assertTrue(gate(row, omit)["passed"])
        for key in ("B", "B_score_C", "B_score_F"):
            self.assertFalse(gate({**row, key:0}, omit)["passed"])
        omit[-1]["B"] = 0
        self.assertFalse(gate(row, omit)["passed"])
        with self.assertRaises(ValueError):
            gate(row, omit[:-1])
