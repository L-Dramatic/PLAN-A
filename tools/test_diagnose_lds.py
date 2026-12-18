"""仅合成数据，运行 python -B -m unittest -v test_diagnose_lds.py。"""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from scipy.stats import spearmanr
from diagnose_lds import run


class TestDiagnostic(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "toy.npz"
        self.out = Path(tmp.name) / "run"
        # 目标 1 和 2 是同一原图；目标 6 是确认组。
        score = np.random.default_rng(17).normal(size=(6, 7))
        score[:, 0] = [0, 0, 0, 2, 3, 5]
        score[:, 2] = -score[:, 1]
        ix = np.array([[0, 1], [1, 2], [3, 5], [0, 4], [2, 3]])
        truth = score[ix].sum(axis=1)
        truth[:, 0] *= -1
        self.data = dict(score=score, truth=truth, indices=ix, label=np.array([7, 7, 7, 7, 3, 3, 7]),
                         target_id=np.arange(7), group=np.array(list("abbcdef")),
                         explore=np.array([1, 1, 1, 1, 1, 1, 0]),
                         margin=np.array([0., .25, .125, .125, .125, 9., 0.]))

    def invoke(self, gap=.25):
        np.savez(self.path, **self.data)
        return run(self.path, self.out, gap)

    def table(self, name):
        with (self.out / name).open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def test_own_and_pairs_and_group_weight(self):
        self.data["official_lds"] = np.array([-1., 1., 1., 1., 1., 1., 1.])
        s = self.invoke()
        self.assertLess(s["official_check"]["max_abs_error"], 1e-12)
        self.assertEqual(s["explore_targets"], 6)
        self.assertEqual(s["coverage"]["joint"]["targets"], 4)
        self.assertEqual(s["coverage"]["joint"]["groups"], 3)
        self.assertAlmostEqual(s["joint_group_weighted"]["own"]["mean"], 1/3)
        p = self.data["score"][self.data["indices"]].sum(axis=1)
        z = self.data["truth"]
        for r in self.table("pairs.csv"):
            i, j = int(r["target_id"]), int(r["donor_id"])
            self.assertTrue(i < 5 and j < 5)
            self.assertNotEqual(self.data["group"][i], self.data["group"][j])
            self.assertAlmostEqual(float(r["lds"]), spearmanr(z[:, i], p[:, j]).statistic)
        case = self.table("cases.csv")[0]
        self.assertEqual(int(case["same_usable_groups"]), 2)
        self.assertAlmostEqual(float(case["same"]), spearmanr(z[:, 0], p[:, 3]).statistic / 2)
        with self.assertRaises(ValueError):
            self.invoke()

    def test_constant_nonfinite_and_no_match(self):
        self.data["score"][:, 0] = 42.
        self.data["truth"][0, 2] = np.nan
        self.data["score"][0, 3] = np.inf
        s = self.invoke(0.)
        self.assertEqual(s["status"], "no_joint_comparison")
        self.assertEqual(s["all_targets"]["own"]["invalid"], 3)
        self.assertEqual(s["invalid_own_fraction"], .5)
        self.assertIsNone(s["joint_group_weighted"]["own_minus_same"]["mean"])

    def test_reject_bad_metadata_and_subsets(self):
        for key, idx, v in [("group", 6, "a"), ("target_id", 1, 0), ("label", 2, 1),
                            ("explore", 0, 3), ("margin", 1, np.nan),
                            ("indices", (0, 0), 7), ("indices", (0, 0), 1),
                            ("indices", (0, 0), 2)]:
            with self.subTest(key=key, value=v):
                arr = self.data[key]
                original = arr[idx]
                arr[idx] = v
                with self.assertRaises(ValueError):
                    self.invoke()
                arr[idx] = original
        self.data["truth"] = self.data["truth"].T
        with self.assertRaises(ValueError):
            self.invoke()


if __name__ == "__main__":
    unittest.main()
