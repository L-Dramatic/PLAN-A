"""018 合成测试。无真实估计调用。"""
import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

import freeze018 as freeze
import metrics018 as metrics
import run018 as run
import summarize018 as public


def plan():
    return np.r_[0, 0, np.arange(20), np.arange(99, -1, -1), np.arange(20, 25),
                 np.arange(39, 24, -1), np.roll(np.arange(300), 55)]


def toy():
    return np.arange(40*300, dtype=float).reshape(40, 300)


def accesses(raw, row):
    _, m, i, g, _ = freeze.parts(row)
    a, b = freeze.expanded(row)
    return raw[np.ix_(i, m)], raw[np.ix_(a, b)], raw[g]


class Budget018(unittest.TestCase):
    def test_leak_and_order(self):
        row = plan()
        a, b = freeze.expanded(row)
        np.testing.assert_array_equal(a, np.arange(20, 40))
        np.testing.assert_array_equal(b, np.r_[np.arange(99, -1, -1), np.arange(245, 300),
                                              np.arange(100, 195)])
        self.assertEqual(len(set(accesses(toy(), row)[1].ravel())), 5000)
        for i, j in ((2, 122), (122, 127), (2, 127), (22, 23), (142, 143)):
            r = row.copy()
            r[i] = r[j]
            with self.assertRaises(ValueError):
                freeze.expanded(r)

    def test_isolation(self):
        row = plan()
        raw = toy()
        orig = accesses(raw, row)
        raw[:20] += 1e8
        now = accesses(raw, row)
        for x, y in zip(orig, now):
            np.testing.assert_array_equal(x, y)
        raw[25:] *= 200
        def small(z):
            return run.predict(np.broadcast_to(z[:, :, None], (5, 100, 2000)), {"S": .23})
        self.assertEqual(small(orig[0]), small(accesses(raw, row)[0]))

    def test_slices_reject_wrong_inputs(self):
        row = plan()
        raw = np.broadcast_to(toy()[:, :, None], (40, 300, 2000))
        small = accesses(raw[:,:,:1], row)[0]
        y = np.broadcast_to(small, (5, 100, 2000))
        run.slices(row, "W500", raw, y)
        with self.assertRaises(ValueError):
            run.slices(row, "W500", raw, y[::-1])

    def test_shuffled_duplicate_missing(self):
        rows = [dict(stream=s, b=b) for s, b in freeze.KEYS]
        random.Random(18).shuffle(rows)
        mapping = freeze.keyed(rows)
        for s, b in freeze.KEYS:
            self.assertEqual(mapping[s, b], dict(stream=s, b=b))
        for invalid in (rows[:-1], rows+[rows[0]], rows[:-1]+[rows[0]]):
            with self.assertRaises(ValueError):
                freeze.keyed(invalid)

    def test_negative_and_tiny(self):
        y = np.zeros((5, 100, 2000), dtype=np.float64)
        y[:, :, 1:] = np.arange(5)[:, None, None]
        y[:, :, 0] = np.arange(5)[:, None]*1e-8
        lam, u, counts = run.small_scale(y)
        self.assertEqual(counts, [1, 2000, 1, 0])
        self.assertEqual(lam, -5.)
        self.assertEqual(u, 0.)
        y[:, :, 0] = 0.
        y[:, :, 1:] += np.arange(100)[None, :, None]*.01
        lam, u, _ = run.small_scale(y)
        self.assertLess(lam, -5.)
        self.assertTrue(np.isnan(u))
        self.assertIsNone(run.product(u, .2))

    def test_all_nan_and_invalid_multiplier(self):
        y = np.zeros((5, 100, 2000))
        r = run.predict(y, {"S": .1})
        self.assertEqual(r["den_tiny"], 2000)
        self.assertEqual(r["z_nan"], 2000)
        self.assertIsNone(r["u"])
        self.assertIsNone(r["W500_S"])
        self.assertIsNone(run.product(float("inf"), .01))
        self.assertIsNone(run.product(1e308, 100))
        with self.assertRaises(ValueError):
            run.small_scale(y.astype("float32"))

    def test_wrong_hash(self):
        with self.assertRaises(ValueError):
            freeze.verify(Path(__file__), "f"*64)

    def test_checkpoint_reuse(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            row = plan()
            run.checkpoint(folder, "a", row, "W500", lambda: dict(u=1.))
            self.assertEqual(run.checkpoint(folder, "a", row, "W500", self.fail)["u"], 1.)
            with self.assertRaises(ValueError):
                run.checkpoint(folder, "b", row, "W500", self.fail)
            bad = row.copy()
            bad[-1], bad[-2] = row[-2], row[-1]
            with self.assertRaises(ValueError):
                run.checkpoint(folder, "a", bad, "W500", self.fail)
            p = folder/"W500_0_0.json"
            r = json.loads(p.read_bytes())
            r["value"]["u"] = 2.
            p.write_text(json.dumps(r))
            with self.assertRaises(ValueError):
                run.checkpoint(folder, "a", row, "W500", self.fail)

    def test_decisions(self):
        self.assertEqual(metrics.decision(200, 0), "stop")
        self.assertEqual(metrics.decision(199, -1.), "incomplete")
        self.assertEqual(metrics.decision(200, -1e-17), "retain")
        self.assertEqual(metrics.joint(["retain", "stop"]), "stop")
        self.assertEqual(metrics.joint(["stop", "incomplete"]), "incomplete")

    def test_paired_decomposition(self):
        a, b = np.array([1., -2., np.nan, 0.]), np.array([-1., 1., 2., 2.])
        result = metrics.compare(a, b)
        self.assertEqual((result["n"], result["smaller"], result["ties"], result["larger"]),
                         (3, 1, 1, 1))
        self.assertAlmostEqual(result["mse_gain"], result["bias_sq_gain"]+result["variance_gain"])
        self.assertAlmostEqual(result["sd"]**2*2/3, result["var_pop"])
        other = public.moments([1., -2., None, 0.], list(b))
        for k in result:
            self.assertAlmostEqual(result[k], other[k])

    def test_sync_omissions(self):
        cols = {k+"_"+x: np.ones(200) for x in "SET" for k in ("R", "W500", "N", "C")}
        cols.update({k+"_S": np.ones(200) for k in ("D5000", "D4500", "Q5000", "W5000")})
        cols["W500_S"][0] = 2.
        cols["C_S"][1] = 3.
        _, leaves = metrics.summarize(0, cols)
        self.assertTrue(all(r["n"] == 199 for r in leaves))
        self.assertLess(leaves[0]["delta"], 0)
        self.assertGreater(leaves[1]["delta"], 0)


if __name__ == "__main__":
    unittest.main()
