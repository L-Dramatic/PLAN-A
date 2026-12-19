"""第 006 轮前向消融的共同分母、方向和冻结判断。仅合成数据。"""
import json
import unittest

import numpy as np

from metrics006 import DRAWS, EXPECTED, ORIGINAL, SEEDS, decision, metrics, zero_entries


def fixture():
    data = dict(target_id=np.array([10, 33, 60, 91]), label=np.zeros(4, int),
                train_label=np.zeros(50, int))
    a = np.arange(40).reshape(4, 10)
    b = np.column_stack([np.arange(40, 44), a[:, :9]])

    def run(ids):
        return dict(lists=ids.copy(), valid=np.ones(4, bool), ties=np.zeros(4, bool),
                    ok=np.array([True, True, False, True]), rho=np.array([.2, .1, np.nan, .4]))

    arms = {k: {g: {s: run(ids) for s in SEEDS} for g, ids in (("A", a), ("B", b))}
            for k in [ORIGINAL, *DRAWS]}
    q = dict(A=np.ones(50), B=np.ones(50))
    q["A"][-1] = 0
    new = {k: dict(A=np.ones(50), B=.1 * np.ones(50)) for k in DRAWS}
    return arms, data, q, new, np.array([[0, 1], [2, 3]])


class ForwardTests(unittest.TestCase):
    def test_disjoint_pairs_first_direction_and_zero_entries(self):
        arms, data, q, new, p = fixture()
        arms[0, 0]["A"][101]["lists"][0, 0] = 49
        for s in SEEDS:
            arms[0, 10]["A"][s]["lists"][1, 0] = 49
        rows, audit, local = metrics(arms, data, q, new, p)
        json.dumps([rows, audit], allow_nan=False)
        self.assertEqual(len(rows), 25)
        original, d1, d10 = rows[0], rows[11], rows[12]
        self.assertEqual((original["T"], original["large_count"], original["first_both"]), (1, 8, .5))
        self.assertEqual((original["first_A_to_B"], original["first_B_to_A"]), (0, 1))
        self.assertEqual([original["gap_" + g] for g in ("A", "B", "cross")], [10, 10, 9])
        self.assertEqual(original["swap_cross"], 0.)
        # 只在一次掩码、一个投影的一个目标多换一张，均值不能按多数投票。
        self.assertEqual((d1["method"], d1["T"]), ("D1_mean", 1 + 1/160))
        self.assertEqual((d10["method"], d10["T"]), ("D10", 1.25))
        self.assertAlmostEqual(d10["q_unit_distance"], 0., places=14)
        self.assertEqual((original["q_zeros_A"], d10["q_zeros_A"]), (1, 0))
        extra = audit["arms"]["r0_d10"]
        self.assertEqual(extra["zero_entries"]["A"]["new_zero_unique_images"], 1)
        self.assertEqual(extra["zero_entries"]["A"]["new_zero_targets"], 1)
        self.assertEqual((d10["new_from_zero_A"], extra["zero_entries"]["A"]["new_zero_share"]), (4, 1))
        self.assertEqual(extra["delta_vs_D1"]["T"]["negative"], 1)
        np.testing.assert_allclose(local["r0_d10_minus_D1_T"], [-.025, 1, 0, 0])
        self.assertEqual(extra["delta_vs_D1"]["T"]["mean"], .24375)

    def test_same_seed_and_twelve_different_seeds(self):
        arms, data, q, new, p = fixture()
        for i, s in enumerate(SEEDS):
            for g in "AB":
                arms[ORIGINAL][g][s]["lists"] = np.tile(10 * i + np.arange(10), (4, 1))
        row = metrics(arms, data, q, new, p)[0][0]
        self.assertEqual((row["T"], row["cross_different"], row["within_A"]), (0, 10, 10))
        self.assertEqual((row["same_cross"], row["swap_cross"], row["gap_cross"]), (10, 10, 0))

    def test_coverage_masks_independent_tie_and_wrong_ids(self):
        arms, data, q, new, p = fixture()
        runs = arms[1, 9]["B"]
        runs[101]["valid"][0] = False
        runs[101]["lists"][0] = -1
        runs[102]["ok"][1], runs[102]["rho"][1] = False, np.nan
        runs[103]["ties"][2] = True
        rows, audit, local = metrics(arms, data, q, new, p)
        self.assertTrue(all((x["n_lists"], x["n_lds"], x["n_pairs"]) == (3, 2, 1) for x in rows))
        np.testing.assert_array_equal(local["pairs"], [[1, 2]])
        self.assertEqual(audit["decision"]["status"], "pending")
        self.assertTrue(any(x["ties"] == 1 for x in audit["exceptions"]))
        runs[103]["target_id"] = data["target_id"][::-1]
        with self.assertRaises(ValueError):
            metrics(arms, data, q, new, p)

    def test_previously_selected_zero_is_not_new(self):
        old = np.array([0., 1., 1.])
        a = {s: np.array([[0, 1]]) for s in SEEDS}
        b = {s: np.array([[2, 0]]) for s in SEEDS}
        counts, by_target = zero_entries(a, b, old, np.ones(3))
        self.assertEqual((counts["selected_old_zero"], counts["new_from_zero"]), (4, 0))
        self.assertEqual(by_target.tolist(), [0])

    def test_both_repeats_and_strict_cross_seed_threshold(self):
        base = dict(T=-.5, cross_different=-.0001, lds_A=-.01, lds_B=-.01,
                    gap_A=-.25, gap_B=-.25, gap_cross=-.25)
        effects = {r: (base, {"T": .15}) for r in (0, 1)}
        out = decision(EXPECTED, effects)
        self.assertEqual(out["status"], "candidate")
        self.assertFalse(out["repeats"]["0"]["T_better_than_D1"])
        for metric in base:
            value = -.49 if metric == "T" else 0 if metric == "cross_different" else base[metric]-.001
            bad = dict(base, **{metric: value})
            one = {0: effects[0], 1: (bad, {"T": -.9})}
            outcome = decision(EXPECTED, one)
            self.assertEqual(outcome["status"], "stop")
            self.assertEqual(outcome["repeats"]["1"]["failed"], [metric])
        for k in EXPECTED:
            counts = dict(EXPECTED, **{k: EXPECTED[k] - 1})
            self.assertEqual(decision(counts, effects)["status"], "pending")
