"""用合成名单检验跨组的种子配对与有效分母。"""
import unittest

import numpy as np

from history005 import SEEDS, cross_group


def runs(methods=("Joint",), targets=1):
    return {g: {m: {s: dict(lists=np.tile(np.arange(10), (targets, 1)),
                            valid=np.ones(targets, bool), seed=s, group=g, method=m)
                    for s in SEEDS} for m in methods} for g in ("A", "B")}


class HistoryTests(unittest.TestCase):
    def test_cross_negative_excess_and_matched_seeds(self):
        # A、B 各用两份互斥名单，位置互换。同编号均相异，异编号中仅四次相异。
        data = runs()
        for seed in SEEDS:
            data["A" if seed < 103 else "B"]["Joint"][seed]["lists"] += 10
        row, = cross_group(data)
        self.assertEqual((row["within_pairs_each"], row["different_pairs"], row["same_pairs"]),
                         (6, 12, 4))
        self.assertAlmostEqual(row["within_A"], 20/3)
        self.assertAlmostEqual(row["within_B"], 20/3)
        self.assertAlmostEqual(row["cross_different"], 10/3)
        self.assertAlmostEqual(row["cross_same"], 10)
        self.assertAlmostEqual(row["excess"], -10/3)

    def test_directed_first_and_common_targets(self):
        data = runs(("Joint", "DF512", "Fixed-A", "SI", "SI-fine"), 3)
        # A 首位不在 B，B 首位仍在 A。第三个目标在最后一个方法中缺失。
        for s in SEEDS:
            data["B"]["Joint"][s]["lists"][0] += 1
        data["A"]["SI-fine"][104]["valid"][2] = False
        data["A"]["SI-fine"][104]["lists"][2] = -1
        rows = cross_group(data)
        self.assertEqual(len(rows), 5)
        self.assertTrue(all(r["n_lists"] == 2 and r["first_trials_each"] == 8 for r in rows))
        self.assertEqual(rows[0]["first_A_to_B"], .5)
        self.assertEqual(rows[0]["first_B_to_A"], 0.)
        self.assertEqual(rows[0]["first_both"], .25)

    def test_bad_seed_and_repeated_id(self):
        cases = runs()
        cases["B"]["Joint"][101]["seed"] = 103
        with self.assertRaises(ValueError):
            cross_group(cases)
        cases = runs()
        cases["B"]["Joint"][102]["lists"][0, 1] = 0
        with self.assertRaises(ValueError):
            cross_group(cases)
        del cases["B"]["Joint"][102]
        with self.assertRaises(ValueError):
            cross_group(cases)


if __name__ == "__main__":
    unittest.main()
