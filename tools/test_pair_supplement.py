"""离线补表的分母、运算顺序和分组保护。"""
import unittest

import numpy as np

from export_pair_supplement import contrasts, tables


class SupplementTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(82)
        self.g, self.d = rng.normal(size=(2, 2, 12, 8))
        self.labels = np.repeat([0, 3], 4)
        self.mask = np.ones(8, dtype=bool)

    def test_fixed_columns(self):
        y = np.random.default_rng(12).normal(size=(2, 12, 2, 8))
        y[1, 11, :, :2] = 0
        a = np.tile([[1.], [-1.]], (1, 8))/np.sqrt(2)
        g, d, mask = contrasts(y, a, -a)
        self.assertEqual(g.shape, (2, 12, 8))
        self.assertEqual(d.shape, (2, 12, 6))
        pairs, digits = tables("test", g, d, self.labels, mask)
        self.assertEqual({(r["n_G"], r["n_d"]) for r in pairs}, {(8, 6)})
        self.assertEqual((digits[0]["n_G"], digits[0]["n_d"]), (4, 2))
        self.assertEqual(digits[1]["V_F"], "NA")
        self.assertEqual(digits[1]["V_C_lt_F"], "NA")
        with self.assertRaises(ValueError):
            contrasts(y*0, a, -a)

    def test_square_before_average_and_omit(self):
        self.g[0, 0] = [1, -1]*4
        self.g[0, 1] = 0
        rows, _ = tables("test", self.g, self.d, self.labels, self.mask)
        self.assertEqual(len(rows), 132)
        self.assertEqual(rows[0]["half_sq_G"], .5)
        for side, x in zip("CF", self.g):
            for drop in range(12):
                keep = [r["half_sq_G"] for r in rows if r["layout"] == side and drop not in (r["r"], r["s"])]
                self.assertEqual(len(keep), 55)
                self.assertAlmostEqual(np.mean(keep), np.delete(x, drop, axis=0).var(0, ddof=1).mean())

    def test_signs_and_empty_pearson_group(self):
        self.g[:, :, :4] = 0
        self.g[0, 0, 1] = 2
        self.g[1, 0, 3] = 1
        self.mask[:4] = False
        _, digits = tables("test", self.g, self.d[..., self.mask], self.labels, self.mask)
        row = digits[0]
        self.assertEqual((row["V_C_gt_F"], row["V_C_eq_F"], row["V_C_lt_F"]), (1, 2, 1))
        self.assertEqual((row["n_d"], row["P_C"], row["P_F"]), (0, "NA", "NA"))

    def test_no_singletons(self):
        self.mask[:3] = False
        with self.assertRaises(ValueError):
            tables("test", self.g, self.d[..., self.mask], self.labels, self.mask)
        self.labels[0] = 2
        with self.assertRaises(ValueError):
            tables("test", self.g, self.d, self.labels, np.ones_like(self.mask))
