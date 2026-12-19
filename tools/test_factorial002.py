"""第 002 轮离线测试。纯 NumPy 合成面板，不读取实验数据或权重。"""
import unittest

import numpy as np

from factorial002 import (ARMS, fixed_pairs, list_rows, overlap, score_rows,
                          strata, topk)


class FactorialTests(unittest.TestCase):
    def test_invalid_lists_and_boundary_ties(self):
        # 行号与训练 ID 逆序。第 10 和第 11 名并列，必须先选较小的 ID。
        ids = np.arange(13)[::-1]
        labels = np.r_[np.zeros(12), 1]
        x = np.tile(np.arange(13., 0., -1)[:, None], (1, 6))
        x[10, 0] = x[9, 0]
        x[:, 1] = 0.
        x[:, 2] = 4.
        x[3, 3] = np.inf
        x[-1, 5] = np.nan
        ql = np.array([0, 0, 0, 0, 1, 0])
        k, ok, tied = topk(x, ids, labels, ql)
        self.assertEqual(ok.tolist(), [True, False, False, False, False, True])
        self.assertEqual(tied.tolist(), [True, False, False, False, False, False])
        self.assertEqual(k[0, -1], ids[10])
        self.assertTrue((k[~ok] == -1).all())
        self.assertFalse(topk(x, ids, labels, ql, same=False)[1][5])
        self.assertEqual(overlap(k[ok], k[ok][:, ::-1]).tolist(), [10, 10])
        with self.assertRaises(ValueError):
            overlap(k, k)

    def test_fixed_id_alignment(self):
        ids = np.array([100, 3, 8, 2, 40, 7])
        original = np.array([[7, 8], [2, 100]])
        self.assertEqual(fixed_pairs(ids, original).tolist(), [[5, 2], [3, 0]])
        with self.assertRaises(ValueError):
            fixed_pairs(ids, np.array([[7, 8], [8, 100]]))
        with self.assertRaises(ValueError):
            fixed_pairs(ids, np.array([[7, 8], [9, 100]]))

    def test_denominators_and_interaction(self):
        # 第 0 列恢复，第 1 和第 2 列分别在 SO 和 OS 中丢失。
        # 第 3 列真值恒定，但候选仍然有定义。
        t, n = 12, 8
        truth = np.tile(np.arange(4.)[:, None], (1, n))
        truth[:, 3] = 0.
        pairs = np.arange(n).reshape(-1, 2)
        data = {}
        for arm in (*ARMS, "repeat", "old_OO", "old_SS"):
            x = np.tile(np.arange(t, dtype=float)[:, None], (1, n))
            if arm in ("OO", "repeat", "old_OO"):
                x[:, 0] = 0.
            if arm == "SO":
                x[:, 1] = 0.
            if arm == "OS":
                x[:, 2] = 0.
            if arm == "SS":
                x[:, 4] *= -1.
                x[1, 6] = x[2, 6]  # 边界并列
            data[arm] = dict(truth=truth, indices=np.arange(4)[:, None], score=x,
                             train_id=np.arange(t), label=np.zeros(n), train_label=np.zeros(t),
                             official_lds=np.ones(n), grad_nonfinite_count=np.r_[1, np.zeros(n-1)])
        masks = strata(data["OO"]["grad_nonfinite_count"], 1)
        rows, rho, common, audit = score_rows(1, data, pairs, masks)
        self.assertEqual(np.flatnonzero(common).tolist(), [4, 5, 6, 7])
        self.assertEqual(audit["OO"]["valid"], 6)
        self.assertEqual(audit["OO"]["intersections"]["zero_score+sum_constant"], 1)
        by_arm = {r["arm"]: r for r in rows if r["stratum"] == "all"}
        self.assertEqual(by_arm["SO"]["lost"], 1)
        self.assertEqual(by_arm["SO"]["recovered"], 1)
        self.assertAlmostEqual(by_arm["SO"]["lost_mean"], 1.)
        self.assertAlmostEqual(by_arm["SO"]["recovered_mean"], 1.)
        self.assertEqual(by_arm["interaction"]["delta_n"], 4)
        self.assertAlmostEqual(by_arm["interaction"]["delta_mean"], by_arm["SS"]["delta_mean"])
        self.assertEqual(by_arm["SS"]["included_pairs"], 2)
        self.assertEqual(by_arm["SS"]["excluded_pairs"], 2)
        self.assertTrue(all(r["delta_mean"] is None for r in rows if r["stratum"] == "partial"))
        results = {r["denominator"]: r for r in list_rows(1, data, masks, rho, common)
                   if r["scope"] == "same" and r["after"] == "SS" and r["before"] == "OO"
                   and r["stratum"] == "all"}
        self.assertEqual(results["both"]["recovered"], 1)
        self.assertEqual(results["both"]["n"], 7)
        self.assertEqual(results["both_lds"]["n"], 6)
        self.assertEqual(results["four"]["n"], 5)
        self.assertEqual(results["four_lds"]["n"], 4)
        self.assertEqual(results["four_lds"]["untied_n"], 3)
        self.assertEqual(results["four_lds"]["untied_changed"], 1)
        self.assertAlmostEqual(results["four_lds"]["untied_mean"], 2/3)


if __name__ == "__main__":
    unittest.main()
