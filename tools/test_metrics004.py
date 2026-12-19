"""第 004 轮。用合成名单核对分母、方向、个体差异与固定决策规则。"""
import unittest
import numpy as np

from metrics004 import (METHODS, SEEDS, decide_both, decision, metrics, pair_repeat,
                        retained_pairs)


def fixture():
    results = {}
    for method in METHODS:
        results[method] = {}
        for seed in SEEDS:
            ids = np.arange(60).reshape(6, 10)
            if method == "Joint" and seed == 101:
                ids[:, 0] += 100
                ids[:, 1] += 100
                ids[:, -1] += 100
            results[method][seed] = dict(lists=ids, valid=np.ones(6, bool), ties=np.zeros(6, bool),
                                         ok=np.ones(6, bool), rho=np.full(6, 0.1 * (seed - 100)))
    cohorts = {111: np.arange(6).reshape(3, 2), 105: np.arange(4).reshape(2, 2)}
    return results, cohorts


class MetricsTests(unittest.TestCase):
    def test_shared_unique_and_reversed(self):
        a = np.arange(20).reshape(2, 10)
        p = np.array([[0, 1]])
        self.assertEqual(pair_repeat(a, a[:, ::-1], p)[2].item(), 10)
        self.assertEqual(pair_repeat(a, a[::-1], p)[2].item(), -10)
        shared = a[[0, 0]]
        self.assertEqual(pair_repeat(shared, shared, p)[2].item(), 0)
        for bad in (np.array([[0, 0]]), np.array([[2, 1]]), p.astype(float)):
            with self.assertRaises(ValueError):
                pair_repeat(a, a, bad)
        dup = a.copy()
        dup[0, 1] = dup[0, 2]
        with self.assertRaises(ValueError):
            pair_repeat(a, dup, p)

    def test_filtered_row_positions(self):
        p = np.array([[0, 3], [5, 1], [4, 2]])
        mask = np.array([False, True, True, True, True, True])
        np.testing.assert_array_equal(retained_pairs(p, mask), [[4, 0], [3, 1]])

    def test_complete_seed_denominator_and_omissions(self):
        results, cohorts = fixture()
        x = results["Ridge"][104]
        x["valid"][0], x["lists"][0], x["ok"][5], x["rho"][5] = False, -1, False, np.nan
        x["ties"][1] = True
        rows, pairs, checks, _ = metrics("A", results, cohorts)
        self.assertEqual(len(rows), 4 * (1 + 6 + 4))
        self.assertTrue(all((r["n_lists"], r["n_lds"]) == (5, 5) for r in rows))
        self.assertTrue(all(r["n_pairs"] == (2 if r["cohort"] == 111 else 1) for r in pairs))
        joint = [r for r in rows if r["method"] == "Joint"]
        main = next(r for r in joint if r["scope"] == "all")
        self.assertAlmostEqual(main["lds"], .25)
        self.assertEqual(main["delta_replaced"], 1.5)
        self.assertEqual(main["drop5"], 1.)
        self.assertEqual(main["drop1_rate"], .5)
        self.assertEqual(main["any5_rate"], .5)
        omit = {r["omitted"]: r for r in joint if r["scope"] == "omit"}
        self.assertEqual(omit[101]["delta_replaced"], 0.)
        self.assertEqual(omit[104]["delta_replaced"], 2.)
        self.assertEqual(checks["decision"]["status"], "stop")

    def test_directional_drop_and_seed_mismatch(self):
        results, cohorts = fixture()
        results["Split"][101]["lists"][:, 0] += 100
        results["Split"][102]["lists"] = results["Split"][102]["lists"][:, ::-1]
        rows = metrics("A", results, cohorts)[0]
        row = next(r for r in rows if r["method"] == "Split" and r["seeds"] == "101 102")
        self.assertEqual((row["forward_drop5"], row["reverse_drop5"], row["drop1_rate"]),
                         (1., 0., .5))
        results["Joint"][105] = results["Joint"].pop(101)
        with self.assertRaises(ValueError):
            metrics("B", results, cohorts)
        results["Joint"][101] = dict(results["Joint"].pop(105), seed=102)
        with self.assertRaises(ValueError):
            metrics("B", results, cohorts)

    def test_no_complete_pairs(self):
        results, cohorts = fixture()
        result = results["Single"][102]
        result["valid"][::2] = False
        result["lists"][::2] = -1
        rows, pairs, checks, _ = metrics("A", results, cohorts)
        self.assertTrue(all(r["n_lists"] == 3 and r["n_lds"] == 6 for r in rows))
        self.assertTrue(all(r["n_pairs"] == 0 and r["gap"] is None for r in pairs))
        self.assertEqual(checks["decision"]["status"], "pending")

    def test_missing_control_is_pending(self):
        results, cohorts = fixture()
        del results["Ridge"][104]
        rows, _, checks, _ = metrics("B", results, cohorts)
        self.assertEqual(checks["decision"]["status"], "pending")
        self.assertEqual({r["comparison"] for r in rows}, {"Joint-Split", "Single-Split"})

    def test_decision_boundaries_and_groups(self):
        d = dict(Joint=(.5, .01, .25), Single=(.51, -.02, -.1), Ridge=(.25, -.01, -.25))
        self.assertTrue(decision(d)["Ridge"]["pass"])
        self.assertEqual(decision(d)["status"], "stop")
        d["Ridge"] = (.251, -.01, -.25)
        a = dict(decision=decision(d))
        self.assertEqual(decide_both({"A": a, "B": a}), "candidate")
        d["Single"] = (.499, -.02, -.1)
        b = dict(decision=decision(d))
        self.assertEqual(decide_both({"A": a, "B": b}), "stop")
        self.assertEqual(decide_both({"A": a}), "pending")
        d["Single"] = (.5, .01001, .25)
        self.assertFalse(decision(d)["Single"]["pass"])
        d["Single"] = (.5, .01, .25001)
        self.assertFalse(decision(d)["Single"]["pass"])


if __name__ == "__main__":
    unittest.main()
