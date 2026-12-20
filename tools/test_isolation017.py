"""017 隔离、预算与退化行为，只用合成数据和公开表。"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import freeze017 as freeze
import metrics017 as m
import run017 as run
import summarize017 as public


def sample():
    return np.r_[0, 0, np.arange(20), np.arange(100), np.arange(20, 25),
                 np.arange(25, 40), np.arange(300)]


def synthetic(b=0, ref=.25):
    cal = {key: .1 for key in m.CELLS}
    cal.update(L=.13, den_tiny=0, den_nonpos=0, lambda_nan=0, lambda_inf=0)
    cal["lambda"] = 3.
    return m.score_row(0, b, cal, dict(N_S=.19+b*.00001, C_S=.26), ref)


class Isolation017(unittest.TestCase):
    def test_all_three_intersections(self):
        freeze.parts(sample())
        for i, j in [(2, 122), (122, 127), (2, 127), (127, 130), (22, 23), (142, 143)]:
            a = sample()
            a[i] = a[j]
            with self.assertRaises(ValueError):
                freeze.parts(a)

    def test_nine_blocks_once(self):
        order = np.random.default_rng(17).permutation(300)
        cal = np.random.default_rng(19).permutation(15)
        margins = np.arange(4500, dtype=float).reshape(15, 300, 1)
        pred = np.arange(300).reshape(300, 1)
        seen, calls = [], []
        def estimate(kind, g, ma):
            calls.append(kind)
            if kind == "naive":
                self.assertEqual(ma.shape, (5, 100, 1))
                np.testing.assert_array_equal(ma[:, :, 0] % 300, np.tile(g[:, 0], (5, 1)))
                seen.extend(ma.ravel().tolist())
            else:
                np.testing.assert_array_equal(ma, margins[cal])
            return .1
        out = {}
        run.calibration(pred, margins, cal, order, estimate,
                        lambda name, fn: out.update({name: fn()}))
        self.assertEqual(calls, ["corrected"]+["naive"]*9)
        self.assertEqual(sorted(seen), list(range(4500)))
        self.assertEqual(set(out), {"L", "noise", *m.CELLS})
        for i in range(3):
            for j in range(3):
                start = 500*(i*3+j)
                np.testing.assert_array_equal(np.array(seen[start:start+500]).reshape(5, 100),
                    300*cal[i*5:i*5+5, None]+order[j*100:j*100+100])

    def test_wrong_hash(self):
        with self.assertRaises(ValueError):
            freeze.verify(Path(__file__), "0"*64)

    def test_bound_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            run.scalar(p, ["lock", "draw"], "test", lambda: .5)
            self.assertEqual(run.scalar(p, ["lock", "draw"], "test", self.fail), .5)
            for binding in (["other", "draw"], ["lock", "other"]):
                with self.assertRaises(ValueError):
                    run.scalar(p, binding, "test")
            path = p/"test.json"
            item = json.loads(path.read_bytes())
            item["value"] = .2
            path.write_text(json.dumps(item))
            with self.assertRaises(ValueError):
                run.scalar(p, ["lock", "draw"], "test")

    def test_degenerate_M(self):
        for v in (0., 1e-12, -1e-12, float("nan"), None):
            self.assertIsNone(m.calibrate(.1, [v]*9)[1])
        self.assertIsNone(m.calibrate(None, [.1]*9)[1])
        self.assertAlmostEqual(m.calibrate(.1, [-.1]*9)[1], -1.)
        with self.assertRaises(ValueError):
            m.calibrate(.1, [.1]*8)

    def test_negative_and_tiny_noise(self):
        r = m.noise(np.array([15., 15., 15., 15.]), np.array([1., .5, 4., 2.]))
        self.assertEqual((r["den_tiny"], r["den_nonpos"], r["lambda_nan"]), (1, 2, 1))
        self.assertAlmostEqual(r["lambda"], 5.)
        self.assertIsNone(m.noise(np.array([15.]), np.array([1.]))["lambda"])
        self.assertIsNone(m.predict(.2, 1., -6.)["W"])
        self.assertEqual(m.predict(.2, 1., -5.)["W"], 0.)
        self.assertIsNone(m.predict(.2, None, 0.)["Q"])

    def test_reference_cannot_affect_prediction(self):
        x = synthetic()
        for val in (-.7, None, .8):
            y = synthetic(ref=val)
            for k in ("K", "W", "M", "Q", "lambda", "L"):
                self.assertEqual(x[k], y[k])
        self.assertFalse(synthetic(ref=None)["valid_primary"])

    def test_gate(self):
        self.assertEqual(m.decision(200, -1e-16), "lower")
        self.assertEqual(m.decision(200, 0.), "not_lower")
        self.assertEqual(m.decision(199, -1.), "incomplete")
        self.assertEqual(m.decision(200, None), "incomplete")
        self.assertEqual(public.combine(["lower", "not_lower"]), "stop")
        self.assertEqual(public.combine(["lower", "incomplete"]), "incomplete")

    def test_duplicate_and_reference_mismatch(self):
        rows = [dict(stream=s, b=b, R_S=.2) for s in range(2) for b in range(200)]
        public.pairs(rows)
        with self.assertRaises(ValueError):
            public.pairs(rows[:-1])
        with self.assertRaises(ValueError):
            public.pairs(rows[:-1]+rows[-2:-1])
        rows[-1]["R_S"] = .3
        with self.assertRaises(ValueError):
            public.pairs(rows)

    def test_rebuild_and_invalid(self):
        rows = [synthetic(i) for i in range(200)]
        for missing in (False, True):
            if missing:
                rows[0] = synthetic(ref=None)
            a = m.summary(0, rows)
            b = public.stream(rows)
            a.pop("stream")
            self.assertEqual(set(a), set(b))
            for key in a:
                if key.endswith("decision"):
                    self.assertEqual(a[key], b[key])
                else:
                    self.assertAlmostEqual(a[key], b[key], places=12)
            self.assertEqual(a["Q_vs_W_n"], 199 if missing else 200)
            as_text = {k: "" if v is None else str(v) for k, v in rows[0].items()}
            public.row_check(as_text, self.assertAlmostEqual)
            for key in ("Q", "K", "M", "W", "E_00", "valid"):
                with self.assertRaises((ValueError, AssertionError)):
                    public.row_check({**as_text, key: "42"}, self.assertAlmostEqual)

    def test_identical_errors(self):
        rows = [synthetic(i) for i in range(200)]
        for r in rows:
            r["Q"] = r["C_S"]+5e-13
        self.assertEqual(m.summary(0, rows)["Q_vs_C_S_ties"], 200)


if __name__ == "__main__":
    unittest.main()
