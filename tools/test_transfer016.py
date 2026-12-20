"""016 冻结值、配对、异常和分解测试，仅用公开表及合成输入。"""
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import export016 as export
import freeze016
import run016 as run
import summarize016 as public


class Transfer016(unittest.TestCase):
    def test_calibration_is_ratio_of_means(self):
        rows = public.read(freeze016.OLD / "repeat.csv")
        d = public.calibration(rows)
        self.assertAlmostEqual(freeze016.K, d["streams"][0]["k"], places=12)
        self.assertNotAlmostEqual(freeze016.K, d["streams"][0]["mean_ratio"], places=7)
        self.assertEqual(d["wider"], 185)
        rows[1]["corrected"] = "1"
        with self.assertRaises(ValueError):
            public.calibration(rows)

    def test_strict_gate_and_missing(self):
        self.assertEqual(export.decision(200, 1, 2, 3), "retain")
        for b, d in ((1, 3), (3, 1), (.5, 3), (3, .5)):
            self.assertEqual(export.decision(200, 1, b, d), "reject")
        self.assertEqual(export.decision(199, 1, 2, 3), "incomplete")
        self.assertEqual(export.decision(200, math.nan, 2, 3), "incomplete")
        data = [dict(stream=0, b=i, paired=1, valid=int(i != 1)) for i in range(200)]
        self.assertEqual(export.summarize(0, data)["decision"], "incomplete")

    def test_identical_factors(self):
        u = .17
        f = run.factor(.2, .15)[0]
        s = run.bridge(u, f)
        self.assertAlmostEqual(s, public.bridge(u, f))
        self.assertAlmostEqual(run.bridge(u, 1.), u)
        self.assertAlmostEqual(run.bridge(2., 4.), 1.)
        self.assertAlmostEqual(run.bridge(-2., 4.), -1.)
        self.assertAlmostEqual(s-run.bridge(u, run.factor(.4, .3)[0]), 0.)

    def test_floor_and_clipping(self):
        v = np.ones(3)
        h = np.array([.75, .8, 0])
        p = np.array([.7, -.6, .2])
        q = np.array([1., -1., .2])
        r = run.noise(v, h, p, q)
        self.assertEqual((r["floor"], r["clip"]), (1, 2))
        self.assertAlmostEqual(r["mean_l"], (-.4+.2)/3)
        self.assertAlmostEqual(r["query_diff"], 0.)
        self.assertAlmostEqual(r["theta_diff"], 0.)

    def test_common_amplification_different_covariance(self):
        v, h = np.ones(2), np.array([0., .85])
        p = np.array([.1, .3])
        a = run.noise(v, h, p, np.array([.1, .6]))
        b = run.noise(v, h, p[::-1], np.array([.3, .2]))
        self.assertEqual(a["mean_a"], b["mean_a"])
        self.assertAlmostEqual(a["cov"], .05)
        self.assertAlmostEqual(b["cov"], -.05)
        self.assertAlmostEqual(a["theta_diff"]+b["theta_diff"], 0.)

    def test_fallback(self):
        for v in (0., 1e-12, -1e-12, math.nan):
            self.assertEqual(run.factor(.1, v), (1., 1))
        self.assertEqual(run.factor(.1, 1.1e-12)[1], 0)

    def test_undefined_queries_no_filter(self):
        for v, p in (([1., 0.], [.2, .1]), ([1., 1.], [.2, math.nan])):
            x = run.noise(np.array(v), np.zeros(2), np.array(p), np.array([.2, 0.]))
            self.assertEqual(x["invalid_q"], 1)
            for k in ("cov", "mean_l", "clip", "query_diff", "theta_diff"):
                self.assertIsNone(x[k])

    def test_misalignment_and_completeness(self):
        batch = [dict(stream=0, b=i, valid=1, paired=1) for i in range(200)]
        with self.assertRaises(ValueError):
            export.summarize(0, batch[::-1])
        with self.assertRaises(ValueError):
            export.summarize(0, batch[:-1])
        with self.assertRaises(ValueError):
            public.verify_pair(dict(stream="0", b="1", paired="1"),
                               dict(stream="0", b="2"), freeze016.K, self.assertAlmostEqual)

    def test_checkpoint_binding(self):
        with tempfile.TemporaryDirectory() as d, patch.object(run, "OUT", Path(d)):
            (Path(d)/"scalars").mkdir()
            row = np.arange(12)
            run.checkpoint("test", "a", row, lambda: .5)
            got = run.checkpoint("test", "a", row, self.fail)
            self.assertEqual(got["value"], .5)
            for binding, plan in (("b", row), ("a", row[::-1])):
                with self.assertRaises(ValueError):
                    run.checkpoint("test", binding, plan, self.fail)
            path = Path(d)/"scalars/test.json"
            item = json.loads(path.read_bytes())
            item["value"] = 0.
            path.write_text(json.dumps(item))
            with self.assertRaises(ValueError):
                run.checkpoint("test", "a", row, self.fail)

    def test_quantile_and_variance(self):
        x, y = np.array([-.3, .4, .9]), np.array([.3, -.5, -.4])
        self.assertAlmostEqual(public.quantile(x, 90), np.quantile(x, .9))
        self.assertAlmostEqual(np.var(x+y, ddof=1),
                               np.var(x, ddof=1)+np.var(y, ddof=1)+2*np.cov(x, y)[0, 1])

    def test_two_independent_summaries(self):
        rows = []
        for b in range(200):
            n = .1+b/1e4
            row = dict(stream=0, b=b, paired=1, valid=1, R_T=.15, P=freeze016.K*n,
                       S=run.bridge(n, 1.25))
            for m, f in (("E_", 1.25), ("T_", 1.3)):
                row.update({m+"N": n, m+"U": n, m+"C": run.bridge(n, f),
                            m+"mean_a": 1.25, m+"cov": (f-1.25)*n,
                            m+"mean_l": 0., m+"rho": n, m+"theta": n*f, m+"F": f})
                for field in ("floor", "clip", "invalid_q", "fallback", "zero_g", "zero_v",
                              "diff_N", "diff_C", "theta_diff", "query_diff"):
                    row[m+field] = 0
            rows.append(row)
        summary = export.summarize(0, rows)
        view = [{k: str(v) for k, v in row.items()} for row in rows]
        rebuilt = public.stream(view, freeze016.K)
        self.assertEqual(summary.pop("stream"), 0)
        self.assertEqual(set(summary), set(rebuilt))
        self.assertEqual(summary.pop("decision"), rebuilt.pop("decision"))
        for name, v in summary.items():
            self.assertAlmostEqual(v, rebuilt[name], places=12, msg=name)


if __name__ == "__main__":
    unittest.main()
