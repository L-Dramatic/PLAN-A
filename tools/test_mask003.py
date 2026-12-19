"""用合成数组核对第 003 轮枚举、并列和目标等权。"""
from itertools import combinations
from math import comb
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from scipy.stats import spearmanr

from mask003 import analyze, evaluate, mask_panel, summarize


class MaskTests(unittest.TestCase):
    def test_all_partial_masks_and_q_last(self):
        rng = np.random.default_rng(3)
        for dtype in (np.float32, np.float64):
            k = rng.normal(size=(10, 17)).astype(dtype)
            q = rng.random(17).astype(dtype)
            q[0] = 0
            for r in range(1, 10):
                bad = np.arange(10) >= 10 - r
                x, actual, drop = mask_panel(k, q, bad)
                self.assertEqual(len(x), 1 + comb(10, r))
                self.assertEqual(actual, len(x) - 1)
                self.assertTrue((x[:, 0] == 0).all())
                # 独立按单行遍历，用真实 CUDA 的倒数相乘顺序，最后才乘平均 Q。
                for i, mask in enumerate([(), *combinations(range(10), r)]):
                    row = np.zeros_like(q)
                    for j in range(10):
                        row = (row * j + (0 if j in mask else k[j])) * dtype(1. / (j + 1))
                    np.testing.assert_array_equal(row * q, x[i])
                    self.assertEqual(tuple(np.flatnonzero(drop[i])), mask)
                np.testing.assert_allclose(x[actual], k[~bad].sum(axis=0) * q / 10,
                                           atol=1.e-7, rtol=2.e-6)

    def test_no_mask_on_full_or_clean_failures(self):
        k, q = np.ones((10, 15)), np.ones(15)
        for bad in (np.ones(10, bool), np.zeros(10, bool), np.arange(10), np.arange(9) < 5):
            with self.assertRaises(ValueError):
                mask_panel(k, q, bad)
        with self.assertRaises(ValueError):
            mask_panel(k, q.astype(np.float32), np.arange(10) < 5)

    def test_lists_and_lds_are_independent(self):
        a = np.arange(12., 0., -1)
        x = np.stack([a, a, -a, np.zeros(12), a, a], axis=1)
        x[10, 1] = x[9, 1]
        x[5, 4] = np.inf
        x[:4, 5] = 4.
        ids, labels, ix = np.arange(12)[::-1], np.zeros(12), np.arange(4)[:, None]
        truth = np.array([0., 2., 2., 1.])
        d, rho, tied, le, re = evaluate(x, ids, labels, 0, ix, truth)
        self.assertEqual(d[:3].tolist(), [0, 1, 2])
        self.assertEqual(np.flatnonzero(tied).tolist(), [1])
        self.assertEqual(le[3:5].tolist(), ["constant", "nonfinite"])
        self.assertTrue(np.isnan(d[3:5]).all())
        self.assertTrue(np.isfinite(d[5]))
        self.assertEqual(re[3:].tolist(), ["constant_sum", "nonfinite_score", "constant_sum"])
        self.assertAlmostEqual(rho[0], spearmanr(truth, a[:4]).statistic)
        d, rho, _, le, re = evaluate(x[:, :1], ids, labels, 1, ix, truth)
        self.assertEqual(le[0], "insufficient")
        self.assertTrue(np.isnan(d[0]) and np.isfinite(rho[0]))
        self.assertEqual(evaluate(x[:, :1], ids, labels, 0, ix, truth * 0)[4][0],
                         "constant_truth")

    def test_target_weights_loo_and_ties(self):
        cases = [
            dict(r=1, combinations=10, ties=0, top10_actual=2, top10_equal=0.5,
                 lds_loss_actual=0.1, lds_loss_equal=0.1),
            dict(r=5, combinations=252, ties=1, top10_actual=0, top10_equal=1.,
                 lds_loss_actual=None, lds_loss_equal=None)]
        rows = {(r["r"], r["metric"], r["scope"]): r for r in summarize("test", cases)}
        s = rows["all", "top10", "all"]
        self.assertEqual((s["actual"], s["equal"], s["delta"]), (1., 0.75, 0.25))
        self.assertEqual((s["positive"], s["zero"], s["negative"]), (1, 0, 1))
        self.assertEqual((s["loo_min"], s["loo_max"]), (-1., 1.5))
        self.assertEqual(rows["all", "top10", "untied"]["delta"], 1.5)
        self.assertEqual(rows["all", "lds_loss", "all"]["invalid"], 1)
        self.assertIsNone(rows[5, "lds_loss", "all"]["actual"])
        self.assertIsNone(rows[1, "top10", "all"]["loo_min"])

    @patch("mask003.validate_inputs")
    @patch("mask003.write_rows")
    def test_every_combination_required(self, writer, _):
        # 仅两个目标部分异常。第一个实际屏蔽后仍有效，但其他组合中有一份全零。
        k = np.random.default_rng(5).normal(size=(10, 4, 12)).astype(np.float32)
        k[1:, 1] = 0
        q = np.ones(12, dtype=np.float32)
        bad = np.arange(10)[:, None] >= np.array([10, 9, 8, 0])
        d = dict(train_id=np.arange(12), train_label=np.zeros(12), label=np.zeros(4),
                 target_id=np.arange(4), indices=np.arange(4)[:, None], truth=np.eye(4),
                 score=np.zeros((12, 4)), zero=np.zeros((12, 4)))
        for i in (1, 2):
            x, j, _ = mask_panel(k[:, i], q, bad[:, i])
            d["score"][:, i], d["zero"][:, i] = x[0], x[j]
        rows, audit = analyze("test", k, q, bad, d, Path("."))
        self.assertEqual(audit["partial"], 2)
        self.assertEqual(audit["combinations"], 55)
        self.assertEqual(audit["invalid_reasons_by_row"],
                         {"top10_combination_constant": 1, "lds_loss_combination_constant_sum": 1})
        self.assertEqual((rows[0]["n"], rows[0]["invalid"]), (1, 1))
        cases = writer.call_args_list[0].args[1]
        self.assertIsNone(cases[0]["top10_actual"])
        panels = [p for p in writer.call_args_list[1].args[1] if p["target_id"] == 2]
        self.assertEqual(cases[1]["top10_equal"], np.mean([p["distance"] for p in panels[1:]]))
        self.assertAlmostEqual(cases[1]["lds_loss_equal"],
                               panels[0]["lds"] - np.mean([p["lds"] for p in panels[1:]]))
        d["zero"][0, 2] += 1
        with self.assertRaises(ValueError):
            analyze("test", k, q, bad, d, Path("."))


if __name__ == "__main__":
    unittest.main()
