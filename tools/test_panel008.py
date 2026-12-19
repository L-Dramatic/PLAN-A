"""第 008 轮离线合成测试。"""
import unittest
import numpy as np
from scipy.stats import spearmanr

from forward006 import aggregate
from freeze008 import direct, half, indicators
from metrics008 import decide, jk, masks, ranked, split, support
from panel008 import targets


class Tests(unittest.TestCase):
    def setUp(self):
        self.z = half([[0, 1], [2, 3], [0, 2], [1, 3], [0, 3]], 4)
        self.w = np.eye(4)
        self.p = np.array([[0, 2], [1, 3]])
        self.y = self.z.astype(float)

    def test_pair_orientation_and_constant(self):
        def calc(w, y, p):
            return support(self.z, w, y, p)
        s = calc(self.w, self.y, self.p)
        self.assertTrue((s > 0).all())
        np.testing.assert_allclose(calc(self.w, self.y + np.arange(4), self.p), s)
        np.testing.assert_allclose(calc(self.w, self.y, self.p[:, ::-1]), s)
        np.testing.assert_allclose(calc(self.w[[2, 3, 0, 1]], self.y, self.p), -s)
        self.assertFalse(calc(self.w*0, self.y, self.p).any())
        self.assertFalse(calc(self.w, self.y*0, self.p).any())

    def test_fixed_half_and_repeated_id(self):
        for a in ([[0, 0]], [[1, 4]], [[-1, 1]], [[1]], [[1., 2.]]):
            with self.assertRaises(ValueError):
                half(a, 4)
        with self.assertRaises(ValueError):
            indicators(np.array([[[0, 0]]]), 4)
        with self.assertRaises(ValueError):
            support(self.z, self.w, self.y, [[0, 1], [1, 2]])
        with self.assertRaises(ValueError):
            support(self.z*0, self.w, self.y, self.p)

    def test_unequal_runs_and_equal_lists(self):
        a = np.tile(np.arange(10), (24, 2, 1))
        self.assertEqual(direct(a)[0][0]["identical"], 32)
        self.assertFalse((indicators(a[:8], 11)-indicators(a[8:], 11)).any())
        a[8, 0, 0] = 10
        self.assertEqual(indicators(a[8:], 11)[0, 10], 1/16)
        self.assertEqual(direct(a)[0][0]["D10_lost"], 1)
        g, r, o, d = next(split())
        self.assertEqual((g, r, o, d), ("AB", -1, list(range(8)), list(range(8, 24))))

    def test_mask_order(self):
        draws = np.random.default_rng(8).random((2, 20, 10, 4), dtype=np.float32)
        def avg(x):
            v = np.zeros_like(x[0])
            for j, row in enumerate(x):
                v = (v*j+row)*np.float32(1/(j+1))
            return v
        weights = aggregate(draws)
        for r in (0, 1):
            for g, offset in zip("AB", (0, 10)):
                group = draws[r, offset:offset+10]
                expected = avg([avg(model) for model in group])
                np.testing.assert_array_equal(weights[r, 10][g], expected)
                self.assertFalse(np.array_equal(expected, avg([avg(group[:, d]) for d in range(10)])))

    def test_held_out(self):
        ids = np.arange(299)
        targets(ids, ids)
        for wrong in (np.arange(500), np.arange(1, 300), ids[::-1], ids+201):
            with self.assertRaises(ValueError):
                targets(wrong, ids)

    def test_exact_leave_one(self):
        values = support(self.z, self.w, self.y, self.p)
        for r, got in enumerate(values[1:]):
            keep = np.arange(5) != r
            direct_s = [2*np.cov((self.y[:, i]-self.y[:, j])[keep], ddof=1) for i, j in self.p]
            np.testing.assert_allclose(got, direct_s)
        a = np.array([1, 2, -1, 0, 3])
        self.assertEqual(jk(a)["flips"], 1)
        self.assertAlmostEqual(jk(a)["se"], np.std(a[1:])*np.sqrt(3))

    def test_lds_denominators(self):
        y = self.y.copy()
        y[:, 0] = [1, 0, 0, 0, 0]
        pred = np.stack([self.y, -self.y], axis=1)
        rho = ranked(pred, y)
        valid, both = masks(rho, self.p)
        self.assertEqual(valid["all"][0].sum(), 4)
        self.assertEqual(valid["all"].all(0).sum(), 3)
        self.assertEqual(valid["complete"][1].sum(), 2)
        self.assertEqual(both[1].sum(), 1)
        self.assertAlmostEqual(rho[2, 1, 0], spearmanr(np.delete(y[:, 0], 1),
                               np.delete(pred[:, 1, 0], 1)).statistic)

    def test_gate_strict(self):
        ld = dict(full=.02, se=.01, minimum=.01)
        ds = dict(full=-.2, se=.01, maximum=-.1, minimum=-.3)
        new = dict(jackknife=dict(delta_LDS_all=ld, delta_S=ds),
                   LDS_complete=dict(delta=.01), complete=dict(delta=-.1),
                   S_Out=dict(mean=.5), S_D10=dict(mean=.3))
        old = dict(delta_S=dict(mean=-.2))
        self.assertFalse(decide(old, new)["lds_stable"])
        ld["full"] = .03
        self.assertIn("反向信号", decide(old, new)["status"])
        ld["minimum"] = 0
        self.assertFalse(decide(old, new)["lds_stable"])
