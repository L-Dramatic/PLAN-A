"""第 019 轮合成测试，不读取实测结果。"""
import itertools
from pathlib import Path
import tempfile
import unittest

import numpy as np

from components019 import bridge, factor, finite_bank, noise, variants
from export019 import write_tables
from freeze019 import split
from metrics019 import compare, paths, summarize, verdict
from run019 import checkpoint, select
import summarize019 as independent


def fixtures():
    rows = []
    for method, r, s, b in itertools.product("ST", (5, 20), (0, 1), range(200)):
        a = (0.5 if r == 5 else 1.5) if method == "S" else 4.
        if b == 3 and method == "S":
            a = 2.
        rows.append(dict(method=method, r=r, stream=s, b=b, C=1., A=a, R=0., V=.9,
                         D=.7, W=.8, Z=.2, N=.1, P=.12))
    return rows


class TestRank(unittest.TestCase):
    def setUp(self):
        self.row = np.r_[0, 9, :20, 99:-1:-1, 20:25, 39:24:-1, :300]
        self.y = np.arange(12000.).reshape(40, 300, 1)
        self.g = np.arange(300.).reshape(-1, 1)

    def test_reference_isolation(self):
        y = self.y.copy()
        y[:20] = np.nan
        for r in (5, 20):
            a, b = select(self.row, r, y, self.g)
            np.testing.assert_array_equal(b, self.y[20:20+r, 99::-1])
            np.testing.assert_array_equal(a, self.g[99::-1])

    def test_change_G(self):
        y = self.y.copy()
        y[25:] += 99
        for r in (5, 20):
            first = select(self.row, r, y, self.g)[1]
            second = select(self.row, r, self.y, self.g)[1]
            self.assertEqual(np.array_equal(first, second), r == 5)

    def test_overlap(self):
        for pos, seed in [(122, 0), (127, 20), (127, 1), (23, 99)]:
            row = self.row.copy()
            row[pos] = seed
            with self.assertRaises(ValueError):
                split(row)

    def test_stream_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = self.row.copy()
            for s in (0, 1):
                row[0] = s
                checkpoint(root, "abc", row, "S5", lambda: s+2)
                self.assertEqual(checkpoint(root, "abc", row, "S5", self.fail), s+2)
            with self.assertRaises(ValueError):
                checkpoint(root, "def", row, "S5")
            row[[22, 23]] = row[[23, 22]]
            with self.assertRaises(ValueError):
                checkpoint(root, "abc", row, "S5")
            with self.assertRaises(ValueError):
                checkpoint(root, "abc", row, "S20")

    def test_key_order_missing_duplicates(self):
        records = [dict(stream=s, b=2, R=s+1) for s in (1, 0)]
        def read(rows):
            return independent.index(rows, ["stream", "b"], {(0, 2), (1, 2)})
        self.assertEqual(read(records)[0, 2]["R"], 1)
        self.assertEqual(read(records), read(records[::-1]))
        for rows in (records[:1], records+records):
            with self.assertRaises(ValueError):
                read(rows)

    def test_actual_r_both_divisors(self):
        for r, expected in ((5, 10.), (20, 4.)):
            item = noise(np.array([20.]), np.array([6.]), r)
            self.assertAlmostEqual(item["lambda"], expected)
            self.assertAlmostEqual(item["u"]**2, 1+expected/r)

    def test_negative_tiny_degenerate(self):
        ans = noise(np.array([5., 5.]), np.array([.5, 1.]), 5)
        self.assertEqual((ans["den_tiny"], ans["den_nonpos"], ans["z_nan"]), (1, 2, 1))
        self.assertEqual(ans["lambda"], -10.)
        self.assertIsNone(ans["u"])
        self.assertIsNone(noise(np.zeros(2), np.zeros(2), 20)["lambda"])
        self.assertIsNone(variants(dict(N=.1, U=.2, F=1., u=None))["V"])

    def test_clip_fallback(self):
        for sign in (-1., 1.):
            self.assertAlmostEqual(bridge(2*sign, .5), 6/np.pi*np.arcsin(.25*sign))
            self.assertAlmostEqual(bridge(sign*.4, 10.), sign)
            self.assertEqual(factor(2., sign*1e-12), (1., 1))
        self.assertEqual(factor(.6, .3), (2., 0))

    def test_finite_population(self):
        n, k = .37, .2
        u = (101*n-3*k)/98
        self.assertAlmostEqual(finite_bank(u, k), (298*101*n-600*k)/(98*301))
        self.assertIsNone(finite_bank(None, k))

    def test_decision(self):
        for case, outcome in [([(-1, 1), (-2, 2)], "reversal"), ([(-1, 0), (-2, 1)], "low_only"),
                              ([(0, 1), (-1, 2)], "stop"), ([(-1, 1), (None, 2)], "incomplete")]:
            self.assertEqual(verdict(case), outcome)
            self.assertEqual(independent.decide(case), outcome)

    def test_paths_ties_invalid(self):
        d = paths({k: np.array([i, -i], dtype=float) for i, k in enumerate("CAVDW")})
        self.assertEqual(d["CA"]+d["AD"], d["CV"]+d["VD"])
        self.assertEqual(d["CW"], -16.)
        a = compare(np.array([0., -1., np.nan]), np.array([1., 1.+1e-13, 2.]))
        self.assertEqual((a["n"], a["ties"], a["smaller"]), (2, 1, 1))
        self.assertAlmostEqual(a["mse_gain"], a["bias_sq_gain"]+a["var_gain"])

    def test_synchronized_omit_and_incomplete(self):
        rows = fixtures()
        *_, leaves, result = summarize(rows[::-1])
        self.assertEqual(result, "reversal")
        for i in (3, 203):
            self.assertEqual(leaves[i]["omit_b"], 3)
            self.assertEqual(leaves[i]["change"], 1.)
        rows[0]["A"] = None
        self.assertEqual(summarize(rows)[-1], "incomplete")

    def test_repeat_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = fixtures()
            a, b = Path(tmp)/"a", Path(tmp)/"b"
            self.assertEqual(write_tables(a, rows), write_tables(b, rows))
            for f in a.iterdir():
                self.assertEqual(f.read_bytes(), (b/f.name).read_bytes())


if __name__ == "__main__":
    unittest.main()
