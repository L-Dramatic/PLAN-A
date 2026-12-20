"""信号、配对排除及公开重建的合成与回归测试。"""
import unittest
import numpy as np

from signal014 import (corrected, error, estimates, from_kernel, inner_rows, kernel,
                       recover, total_formula)
from summarize014 import TAGS, sensitivity


class SignalTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(14000).normal(size=(2, 12, 7, 4))

    def test_constant_vector(self):
        x = np.broadcast_to(np.array([2., -3.]), (2, 12, 7, 2))
        result = from_kernel(kernel(x))
        for key in ("Q_WW", "Q_CC", "Q_FF", "Q_CF"):
            self.assertEqual(result[key], 13.)
        self.assertEqual(result["V_W"], 0)
        error(corrected(x), total_formula(x))

    def test_zero(self):
        result = from_kernel(kernel(self.x*0))
        self.assertTrue(all(v == 0 for v in result.values()))

    def test_diagonal_excluded_and_negative_retained(self):
        x = np.array([1., -1.])[None, :, None, None]
        r = from_kernel(kernel(np.concatenate([x, x])))
        self.assertEqual((r["Q_WW"], r["Q_CF"], r["Q_CC"], r["Q_FF"]), (-1.,)*4)
        self.assertEqual(r["V_C"], 2.)
        self.assertAlmostEqual(r["noise6_F"], 1/3)

    def test_same(self):
        x = self.x.copy()
        x[1] = x[0]
        result = from_kernel(kernel(x))
        self.assertEqual(result["Q_CC"], result["Q_CF"])
        self.assertEqual(result["V_W"], result["V_F"])

    def test_opposite(self):
        x = self.x.copy()
        x[1] = -x[0]
        result = from_kernel(kernel(x))
        self.assertEqual(result["Q_WW"], 0.)
        self.assertEqual(result["V_W"], 0.)
        self.assertEqual(result["Q_CC"], -result["Q_CF"])

    def test_joint_permutation_and_transpose(self):
        k = kernel(self.x)
        perm = np.roll(np.arange(12), 3)
        error(kernel(self.x[:, perm]), k[:, perm][:, :, perm])
        error(list(from_kernel(k).values()), list(from_kernel(kernel(self.x[:, perm])).values()))
        error(k[:2], k[:2].transpose(0, 2, 1))
        error(k[2].T, kernel(self.x[::-1])[2])
        self.assertFalse(np.allclose(k[2].T, k[2]))

    def test_incomplete(self):
        for x in (self.x[:, :1], self.x[:, :, :0], self.x[:1], self.x*np.nan):
            with self.assertRaises(ValueError):
                kernel(x)
        rows = inner_rows("test", "z", kernel(self.x), 7)
        for bad in (rows[:-1], rows[:-1]+[rows[0]], rows[:-1]+[dict(rows[-1], K_CF="inf")]):
            with self.assertRaises(ValueError):
                recover(bad, targets=7)

    def test_all_omissions(self):
        k = recover(inner_rows("test", "z", kernel(self.x), 7)[::-1], targets=7)
        _, rows, errs = estimates("test", "z", k, 7, self.x)
        self.assertLess(max(errs), 1e-12)
        self.assertEqual(len(rows), 12)
        for i, row in enumerate(rows):
            x = np.delete(self.x, i, axis=1)
            self.assertEqual(row["ordered_pairs"], 110)
            error(row["Q_WW"], total_formula(x)[3])
            error(row["V_W"], x.mean(0).var(0, ddof=1).sum(1).mean())

    def test_public_regressions(self):
        for tag in TAGS:
            result = sensitivity(tag)
            self.assertLess(result["leave_mean_error"], 1e-11)
            self.assertEqual(len(result["B6"]["flips"]), 1)
