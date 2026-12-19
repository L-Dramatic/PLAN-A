"""只用合成名单检验四格互换、条件分层和入样关联。"""
import json
import unittest

import numpy as np

from swap006 import CELLS, SEEDS, analyze, association, bounds, decide


def fixture():
    cells = {k: {} for k in CELLS}
    for s in SEEDS:
        for k in CELLS:
            ids = np.tile(np.arange(10), (299, 1))
            # 目标 0 只随 K 变，目标 1 不变，其他 297 个只随 Q 变。
            if k[0] == "B":
                ids[0, :2] += 10
            if k[1] == "B":
                ids[2:, 0] = 10
                ids[2:] = ids[2:, ::-1]
            cells[k][s] = dict(seed=s, lists=ids, valid=np.ones(299, bool),
                               ties=np.zeros(299, bool))
    count = np.full(299, 2)
    count[:2] = 4, 0
    return cells, count


class SwapTests(unittest.TestCase):
    def test_edges_diagonals_and_first_directions(self):
        cells, count = fixture()
        cells["AB"][101]["ties"][1] = True
        rows, audit, local = analyze(cells, count)
        self.assertEqual(len(rows), 18)
        self.assertEqual(audit["decision"], "Q")
        self.assertEqual(audit["summary"]["all"]["targets"]["delta"]["minimum"], -2)
        self.assertEqual(audit["summary"]["all"]["targets"]["delta"]["positive"], 297)
        self.assertEqual(audit["bounds"]["AB_BA"]["checked"], 4 * 299)
        self.assertEqual(rows[0]["tied_targets"], 1)
        self.assertEqual(rows[0]["AA_AB_forward"], 297 / 299)
        self.assertEqual(rows[0]["AA_AB_reverse"], 0.)
        self.assertEqual(rows[0]["AA_AB_drop1"], 297 / 598)
        self.assertEqual(rows[0]["T"], 1.)
        self.assertEqual(rows[0]["DQ"], 297 / 299)
        self.assertEqual(rows[0]["DK"], 2 / 299)
        self.assertEqual(rows[0]["AB_BA"], 1.)
        self.assertEqual(rows[9]["n"], 298)
        self.assertEqual(rows[9]["delta"], 295 / 298)
        self.assertEqual(local["T"].shape, (4, 299))
        json.dumps([audit, rows], allow_nan=False)

    def test_swap_axes_and_single_seed(self):
        cells, count = fixture()
        swapped = {k: cells[k[::-1]] for k in CELLS}
        self.assertEqual(analyze(swapped, count)[1]["decision"], "K")
        for s in SEEDS[1:]:
            for k in CELLS:
                cells[k][s] = cells["AA"][s]
        rows, audit, _ = analyze(cells, count)
        self.assertEqual(audit["decision"], "unclear")
        self.assertEqual(rows[5]["omitted"], 101)
        self.assertEqual(rows[5]["delta"], 0.)
        self.assertAlmostEqual(rows[0]["delta"], rows[1]["delta"] / 4)

    def test_rule_and_bounds(self):
        self.assertEqual(decide(.5, [.1] * 4), "Q")
        self.assertEqual(decide(-.5, [-.1] * 4), "K")
        self.assertEqual(decide(.4999, [.5] * 4), "unclear")
        self.assertEqual(decide(.5, [1., 1., 1., 0.]), "unclear")
        self.assertEqual(decide(-.5, [-1., -1., -1., .1]), "unclear")
        values = {k: np.ones(1) for k in ("DQ", "DK", "AA_BB", "AB_BA")}
        with self.assertRaises(ValueError):
            bounds(dict(values, delta=np.array([2.])))

    def test_joint_validity_and_bad_seed(self):
        cells, _ = fixture()
        x = cells["BA"][102]
        x["valid"][0], x["lists"][0] = False, -1
        rows, audit, _ = analyze(cells, np.zeros(299))
        self.assertEqual(audit["decision"], "pending")
        self.assertTrue(all(r["n"] == 298 for r in rows[:9]))
        self.assertTrue(all(r["delta"] is None for r in rows[9:]))
        x["seed"] = 101
        with self.assertRaises(ValueError):
            analyze(cells, np.zeros(299))

    def test_association_candidates_and_distinct_images(self):
        cells, count = fixture()
        data = dict(train_id=np.arange(5000), train_label=np.zeros(5000), label=np.zeros(299))
        a = np.full(5000, 5, dtype=np.uint8)
        a[0], a[10] = 6, 4
        b = 10-a
        qa = (10-a)/10
        qb = (10-b)/10
        stats = association(cells, data, qa, qb, dict(A=a, B=b))
        self.assertEqual(stats["candidates"]["combinations"]["n"], 299*5000)
        self.assertEqual(stats["candidates"]["unique"]["n"], 5000)
        self.assertEqual(stats["extreme"]["combinations"]["n"], count.sum())
        self.assertEqual(stats["extreme"]["unique"]["n"], 4)
        self.assertEqual(stats["selected"]["unique"]["n"], 12)
        self.assertAlmostEqual(stats["candidates"]["unique"]["pearson"], -1.)
        self.assertEqual(stats["A_frequent"]["combinations"]["n"], count.sum() // 2)
        self.assertGreater(stats["B_frequent"]["combinations"]["mean_q_diff"], 0)
        json.dumps(stats, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
