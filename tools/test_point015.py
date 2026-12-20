"""015 的抽样、阶段门控、误差和公开表测试。无需下载训练缓存。"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import export015
import inputs015
import run015
import summarize015


def split(n, b, r):
    p = np.random.default_rng([0, 7, b]).permutation(n)
    return np.sort(p[:r]), np.sort(p[r:])


class Point015(unittest.TestCase):
    def test_continuous_draws(self):
        for i in (0, 1):
            actual = inputs015.draws(split, i)
            rng = np.random.default_rng([0, 5, 100, i, 2, 7])
            for b, row in enumerate(actual):
                a, z = split(40, b, 20)
                m = rng.choice(300, 100, False)
                s = rng.choice(z, 5, False)
                np.testing.assert_array_equal(row, np.r_[b, a, m, s])
                self.assertFalse(set(s) & set(a))
            self.assertFalse(actual.flags.writeable)

    def test_overlap(self):
        with self.assertRaises(ValueError):
            inputs015.draws(lambda *_: (np.arange(20), np.arange(20)), 0)

    def test_input_reuse_and_checkpoint(self):
        g = np.arange(300)[:, None]
        y = np.arange(40*300).reshape(40, 300, 1)
        plan = inputs015.draws(split, 0)
        seen = []
        def fake(k, x, z):
            seen.append((x.tobytes(), z.tobytes()))
            return np.nan if len(seen) == 1 else 0.
        with tempfile.TemporaryDirectory() as tmp, patch.object(run015, "OUT", Path(tmp)), \
                patch("builtins.print"):
            def call(k):
                return run015.block(k, k, plan, g, y, fake, "test")
            a, h = call("naive")
            self.assertIsNone(a[0])
            self.assertEqual((a, h), call("naive"))
            _, h2 = call("corrected")
            self.assertEqual(h, h2)
            self.assertEqual(seen[:200], seen[200:])
            path = Path(tmp) / "naive.json"
            record = json.loads(path.read_bytes())
            record["values"][1] = 3.
            run015.save(path, record)
            with self.assertRaises(ValueError):
                call("naive")

    def test_wrong_hash(self):
        with self.assertRaises(ValueError):
            inputs015.verify(Path(__file__), "0"*64)

    def test_sample_sd_and_identity(self):
        s = run015.stats([None, -1., 1., 3.])
        self.assertEqual((s["n"], s["bias"], s["sd"]), (3, 1., 2.))
        self.assertAlmostEqual(s["rmse"]**2, 11/3)
        self.assertLess(summarize015.identity(s), 1e-14)
        self.assertIsNone(run015.stats([1])["sd"])
        self.assertIsNone(run015.stats([])["rmse"])

    def test_invalid(self):
        for t in ("nan", "inf", "-inf"):
            with self.assertRaises(ValueError):
                summarize015.number(t)
            with self.assertRaises(ValueError):
                run015.stats([float(t)])
        self.assertEqual(run015.errors([None, 1., 0.], [0., None, 2.]), [None, None, -2.])

    def test_common_denominator(self):
        s = export015.paired([0, None, 1, -2, 0], [1e-12, 99, None, -1, 1])
        self.assertEqual([s[k] for k in ("n", "ties", "smaller", "larger")], [3, 1, 1, 1])
        self.assertEqual(s["naive_bias"], -2/3)
        self.assertEqual(s["median"], 1e-12)
        self.assertIsNone(export015.paired([None], [1])["p90"])

    def test_gate(self):
        refs = [1.]*200
        rows = {k: refs.copy() for k in inputs015.KINDS}
        targets = {k: dict(bias=0., sd=0., rmse=0.) for k in rows}
        targets["reference"] = dict(mean=1., sd=0.)
        self.assertTrue(run015.gate(refs, rows, targets)["passed"])
        targets["reference"]["sd"] = 1.01e-8
        self.assertFalse(run015.gate(refs, rows, targets)["passed"])
        targets["reference"]["sd"] = 0.
        rows["naive"][1] = None
        self.assertFalse(run015.gate(refs, rows, targets)["passed"])

    def test_duplicate_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "repeat.csv"
            export015.table(p.parent, p.name, [dict(stream=0, b=0)]*2)
            with self.assertRaises(ValueError):
                summarize015.indexed(p, "stream", "b")

    def test_public_roundtrip_and_tampering(self):
        refs = [0.5]*200
        estimates = {k: refs.copy() for k in inputs015.KINDS}
        targets = {k: dict(bias=0., sd=0., rmse=0., n_defined=200) for k in estimates}
        targets["reference"] = dict(mean=0.5, sd=0.)
        gate = run015.gate(refs, estimates, targets)
        rows, summary, pairs = [], [], []
        for i in range(2):
            for b in range(200):
                rows.append(dict(stream=i, b=b, reference=.5, naive=.5, corrected=.5,
                                 naive_error=0., corrected_error=0., naive_valid=1, corrected_valid=1,
                                 naive_reason="", corrected_reason=""))
            for j, k in enumerate(inputs015.KINDS):
                summary.append(dict(stream=i, kind=k, original=int(i == j), total=200,
                                    n=200, bias=0., sd=0., rmse=0.,
                                    **{"target_"+m: v if i == j else None
                                       for m, v in targets[k].items()}))
            pairs.append(dict(stream=i, **export015.paired([0.]*200, [0.]*200)))
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            export015.table(folder, "summary.csv", summary)
            export015.table(folder, "paired.csv", pairs)
            def rebuild():
                export015.table(folder, "repeat.csv", rows)
                return summarize015.rebuild(folder, gate, targets)
            result = rebuild()
            self.assertEqual(result["primary"]["reference"]["n"], 200)
            self.assertEqual(result["paired"]["1"]["ties"], 200)
            for key, bad in (("reference", .6), ("naive", ""), ("corrected", "NaN"),
                             ("corrected_error", 1e-6), ("naive_valid", 0)):
                old, rows[-1][key] = rows[-1][key], bad
                with self.assertRaises(ValueError):
                    rebuild()
                rows[-1][key] = old
            rows.pop()
            with self.assertRaises(ValueError):
                rebuild()


if __name__ == "__main__":
    unittest.main()
