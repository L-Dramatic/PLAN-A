"""第五轮预先决策与分母核对。仅使用合成名单、假想的效应值和种子。"""
import json
import unittest

import numpy as np

from metrics005 import (METHODS, SEEDS, decide_both, fixed_rule, metrics,
                        si_rule, validate_ids)


def fixture():
    results = {}
    for method in METHODS:
        results[method] = {}
        for seed in SEEDS:
            ids = np.arange(60).reshape(6, 10)
            rho = np.full(6, .25)
            if method == "Fixed-A" and seed == 101:
                ids[:, -1] += 60
                ids = ids[:, ::-1]
                rho -= .08
            results[method][seed] = dict(seed=seed, method=method, lists=ids, rho=rho,
                                         valid=np.ones(6, bool), ok=np.ones(6, bool),
                                         ties=np.zeros(6, bool))
    return results, np.arange(6).reshape(3, 2)


def effect(d=0., lds=0., gap=0., **kw):
    return dict(delta_replaced=d, delta_lds=lds, delta_gap=gap,
                n_lists=299, n_lds=298, n_pairs=111, **kw)


def decisions(fixed, coarse, fine, other=None):
    si = {"SI": {"Fixed-A": coarse, "DF512": other or coarse},
          "SI-fine": {"Fixed-A": fine, "DF512": other or fine}}
    return dict(decision=dict(fixed=fixed, si=si))


class MetricTests(unittest.TestCase):
    def test_primary_budget_and_omissions(self):
        ok = effect(.25, -.01, -.25)
        self.assertEqual(fixed_rule(ok, [])["status"], "stop_df")
        for x in (effect(.25001), effect(lds=-.01001), effect(gap=-.25001)):
            self.assertEqual(fixed_rule(x, [])["status"], "exceeds_budget")
        failed = effect(.5, -.02, -.5)
        omissions = [dict(ok if s == 102 else failed, omitted=s) for s in SEEDS]
        result = fixed_rule(failed, omissions)
        self.assertEqual(result["rescued_by_omitting"], [102])
        self.assertTrue(result["unstable"])
        for key in ("n_lists", "n_lds", "n_pairs"):
            self.assertEqual(fixed_rule(dict(ok, **{key: ok[key]-1}), [])["status"], "pending")

    def test_consistent_conflict_both_grids_same_control(self):
        fixed = fixed_rule(effect(), [])
        pos = si_rule(effect(.5, .01))
        neg = si_rule(effect(-.5, -.01))
        flat = si_rule(effect(.499, .03))
        strong = si_rule(effect(-.5, .02, .1))
        self.assertTrue(strong["dominates"])
        a, b = decisions(fixed, pos, pos, flat), decisions(fixed, pos, pos, neg)
        self.assertEqual(decide_both({"A": a, "B": b})["conflicts"], ["Fixed-A"])
        for other in (decisions(fixed, neg, neg), decisions(fixed, pos, flat),
                      decisions(fixed, flat, flat, pos)):
            self.assertFalse(decide_both({"A": a, "B": other})["conflicts"])
        self.assertTrue(decide_both({"A": a, "B": decisions(fixed, pos, flat)})["grid_sensitive"])
        uncertain = decisions(fixed_rule(None, []), flat, flat)
        self.assertEqual(decide_both({"A": uncertain, "B": a})["fixed_status"], "stop_df")
        self.assertEqual(decide_both({"A": a, "B": uncertain})["fixed_status"], "pending")

    def test_denominators_locked_and_fine_separate(self):
        results, pairs = fixture()
        for name, i in (("Joint", 0), ("SI-fine", 2)):
            x = results[name][104]
            x["lists"][i] = -1
            x["valid"][i] = False
        x = results["SI"][103]
        x["rho"][2:4], x["ok"][2:4] = np.nan, False
        rows, direct, checks, _ = metrics("A", results, pairs)
        four = [r for r in rows if r["comparison"] == "four"]
        self.assertTrue(all((r["n_lists"], r["n_lds"], r["n_pairs"]) == (5, 4, 2) for r in four))
        self.assertNotIn("SI-fine", {r["method"] for r in four})
        control = [r for r in rows if r["comparison"] == "Fixed-A_vs_DF512"]
        self.assertTrue(all((r["n_lists"], r["n_lds"], r["n_pairs"]) == (6, 6, 3)
                            for r in control))
        self.assertEqual(checks["decision"]["fixed"]["status"], "pending")
        json.dumps([checks, rows, direct], allow_nan=False)

    def test_direct_is_not_projection_repeat(self):
        results, pairs = fixture()
        rows, direct, _, _ = metrics("B", results, pairs)
        main = [r for r in rows if r["comparison"] == "Fixed-A_vs_DF512" and
                r["method"] == "Fixed-A"]
        row = next(r for r in main if r["scope"] == "all")
        self.assertEqual((row["delta_replaced"], row["same"], row["swap"]), (.5, 9.5, 0.))
        self.assertAlmostEqual(row["delta_lds"], -.02)
        self.assertEqual([r["replaced"] for r in main if r["scope"] == "omit"],
                         [0., 2/3, 2/3, 2/3])
        per_seed = [r for r in main if r["scope"] == "seed"]
        self.assertTrue(all(r["replaced"] is None for r in per_seed))
        direct = [r for r in direct if r["method"] == "Fixed-A"]
        pooled = next(r for r in direct if r["scope"] == "all")
        target = next(r for r in direct if r["scope"] == "target")
        self.assertEqual((pooled["same_rate"], pooled["replaced"], pooled["p90"]), (.75, .25, 1.))
        self.assertEqual((pooled["method_drop1_rate"], pooled["reference_drop1_rate"]), (.25, 0.))
        self.assertEqual((target["p90"], target["same_rate"]), (.25, 0.))
        self.assertAlmostEqual(pooled["lds_min"], -.08)
        self.assertAlmostEqual(target["lds_min"], -.02)

    def test_missing_si_and_wrong_seed(self):
        results, pairs = fixture()
        del results["SI"][101]
        rows, _, checks, _ = metrics("B", results, pairs)
        self.assertIn("Fixed-A_vs_DF512", {r["comparison"] for r in rows})
        self.assertNotIn("four", {r["comparison"] for r in rows})
        self.assertEqual(checks["missing"]["SI"], [101])
        results["Fixed-A"][104]["seed"] = 103
        with self.assertRaises(ValueError):
            metrics("B", results, pairs)

    def test_tie_zero_and_wrong_id(self):
        from factorial002 import topk
        x = np.zeros((11, 2))
        x[:9, 0] = 1.
        ids, valid, tied = topk(x, np.arange(11)[::-1], np.zeros(11), np.zeros(2))
        self.assertTrue(tied[0] and not valid[1] and ids[0, -1] == 0)
        data = dict(label=np.zeros(2), train_label=np.zeros(11), target_id=np.array([9, 25]))
        result = dict(lists=ids, valid=valid, target_id=data["target_id"])
        validate_ids(data, result)
        with self.assertRaises(ValueError):
            validate_ids(data, dict(result, target_id=np.array([25, 9])))
        with self.assertRaises(ValueError):
            validate_ids(data, dict(result, target_id=np.array([9, 26])))


if __name__ == "__main__":
    unittest.main()
