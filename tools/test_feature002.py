"""固定端点、类别计数和名单集合的离线检查。"""
import unittest

import numpy as np
from scipy.stats import spearmanr

from feature002 import METHODS, compare, fixed_columns, offsets


class TestFeature002(unittest.TestCase):
    def setUp(self):
        # 前两个目标的同类前二集合相同、次序相反，跨类别训练图的贡献不同。
        score = np.array([[9, 7, 1, 2], [8, 8, 3, 1], [3, 1, 9, 7],
                          [4, 5, 4, 6], [5, 7, 0, 2], [2, 8, 6, 4]], dtype=float)
        self.data = dict(train_id=np.arange(6), train_label=np.repeat([0, 1], 3),
                         target_id=np.arange(11, 15), group=np.arange(4),
                         explore=np.ones(4, bool), label=np.zeros(4, int),
                         runner_up=np.array([1, 1, 1, 2]),
                         indices=np.arange(6)[:, None], truth=score)
        self.scores = {key: score.copy() for key in METHODS}
        self.pairs = np.array([[11, 12], [13, 14]])

    def test_fixed_endpoint_guard(self):
        np.testing.assert_array_equal(fixed_columns(self.data, self.pairs[::-1]), [2, 3, 0, 1])
        for bad in (np.array([[11, 12], [12, 13]]), np.array([[11, 15]])):
            with self.assertRaises(ValueError):
                fixed_columns(self.data, bad)
        self.data["explore"][-1] = False
        with self.assertRaises(ValueError):
            fixed_columns(self.data, self.pairs)

    def test_class_count_identity(self):
        a = self.scores["10_OO"]
        ix = np.array([[0, 2], [1, 4], [3, 5]])
        b, raw, shifted, residual = offsets(a, self.data["train_label"], ix)
        lo = a[:3].mean(axis=0)
        hi = a[3:].mean(axis=0)
        np.testing.assert_allclose(raw - shifted, [lo * 2, lo + hi, hi * 2])
        np.testing.assert_allclose(b[:3].mean(axis=0), 0, atol=1e-14)
        self.assertLess(residual.max(), 1e-14)

    def test_equal_sets_with_distinct_order_and_positive_D(self):
        rows, overlaps, _ = compare(self.data, self.scores, self.pairs, k=2)
        first = next(row for row in rows if row["stratum"] == "same_runner")
        # 所有六行都用于 LDS。两列的同标签集合相同，并不强制 D 为零。
        truth = self.data["truth"]
        self.assertAlmostEqual(first["swap"], spearmanr(truth[:, 0], truth[:, 1]).statistic)
        self.assertAlmostEqual(first["own"], 1)
        self.assertGreater(first["equal_set_D_mean"], 0)
        self.assertEqual(first["H_zero_pairs"], 1)
        self.assertEqual(first["H_invariant_pairs"], 1)
        within = next(x for x in overlaps if x["stratum"] == "same_runner" and x["unit"] == "within_pair")
        self.assertEqual((within["same_set"], within["same_order"]), (1, 0))
        across = next(x for x in overlaps if x["stratum"] == "same_runner" and x["unit"] == "same_target")
        self.assertEqual((across["same_set"], across["same_order"]), (2, 2))

    def test_common_complete_pairs_and_empty_stratum(self):
        self.scores["feature_cos_10"][:, 0] = 0
        rows, _, checks = compare(self.data, self.scores, self.pairs, k=2)
        self.assertEqual(checks["common_pairs"], 1)
        for row in rows:
            self.assertEqual(row["pairs"], int(row["stratum"] != "same_runner"))
            if row["stratum"] == "same_runner":
                self.assertIsNone(row["D"])
                self.assertIsNone(row["delta_own"])
                self.assertEqual(row["H_zero_pairs"], 0)
