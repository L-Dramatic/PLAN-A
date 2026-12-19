"""005 选择器只接收 A 的诊断，拼合时用对折确定的参数。"""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from capture005 import assemble
from freeze005 import CHECKS_004, SEEDS, calibration, median_a
from si005 import COARSE, FINE, select
from summarize005 import grid_audit, load_scores


class FreezeTests(unittest.TestCase):
    def test_order_and_invalid_keys(self):
        keys = [("A", seed, j) for seed in SEEDS for j in range(10)]
        rows = list(zip(keys, range(1, 41)))
        self.assertEqual(median_a(rows[::-1])["lambda64"], 20.5)
        for item in (rows[2], (("B", 101, 0), 1), (keys[0], 0), (keys[0], float("nan"))):
            with self.assertRaises(ValueError):
                median_a([item, *rows[1:]])

    def test_b_diagnostics_never_opened(self):
        runs = {str(s): dict(diagnostics_sha256="p", methods={"Ridge": {"spectrum_s": 2.}})
                for s in SEEDS}

        def mock_read(path):
            if path.name == "checks.json":
                return {"groups": {"A": {"runs": runs}, "B": junk}}
            self.assertTrue(path.parent.name.startswith("A"))
            return [dict(ensemble_id=j, ridge={"lambda64": j + 1}) for j in range(10)]

        with patch("freeze005.read", side_effect=mock_read), patch(
                "freeze005.digest", side_effect=lambda p: CHECKS_004 if p.name == "checks.json" else "p"):
            for junk in (None, {"runs": {"101": float("nan")}}):
                self.assertEqual(calibration()["lambda64"], 5.5)

    def test_held_out_order_and_no_shared_kernel_overwrite(self):
        fold = np.array([1, 0, 0, 1], np.uint8)
        kernels = {1.: np.arange(8).reshape(4, 2), 2.: np.arange(8).reshape(4, 2) + 10}
        out = assemble("SI", {("SI", 0): 1., ("SI", 1): 2.}, fold, kernels)
        np.testing.assert_array_equal(out[:, 0], [0, 12, 14, 6])
        np.testing.assert_array_equal(kernels[2.][:, 0], [10, 12, 14, 16])

    def test_reject_each_holdout_before_loading_scores(self):
        ids = np.arange(299)
        data = dict(target_id=ids, train_id=np.arange(5000))
        fold = (ids % 2).astype(np.uint8)
        cache = dict(group="B", seed=102, fold=fold, train_id=data["train_id"])
        with patch("summarize005.np.load") as load, patch("summarize005.evaluate") as evaluate:
            load.return_value.__enter__.return_value = cache
            for extra in range(299, 500):
                cache["target_id"] = np.r_[ids[:-1], extra]
                with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, "ID 错位"):
                    load_scores(Path("synthetic"), "B", 102, {}, fold, data, {})
            evaluate.assert_not_called()

    def test_reject_changed_denominator_and_nonoptimal_selection(self):
        meta = dict(counts=[150, 149], grids={"SI": COARSE.tolist(), "SI-fine": FINE.tolist()})
        # 单位谱使所有候选在数学上等距，精确使用已记录的浮点距离。
        rows = select(np.ones(2048), np.ones((299, 2048)), (np.arange(299) % 2).astype(np.uint8))
        grid_audit(rows, meta)
        bad = [dict(r) for r in rows]
        bad[0].update(n_calibration=149, excluded_zero=1)
        with self.assertRaisesRegex(ValueError, "分母"):
            grid_audit(bad, meta)
        first = rows[:10]
        old = next(r for r in first if r["selected"])
        other = next(r for r in first if not r["selected"])
        old["selected"], other["selected"] = False, True
        with self.assertRaisesRegex(ValueError, "校准错误"):
            grid_audit(rows, meta)
