"""三投影名单和分数的离线核验。"""
import json
import unittest
from unittest.mock import patch

import numpy as np

from history004 import read_projection, repeat3


class HistoryTests(unittest.TestCase):
    def test_frequency_sets_order_and_directed_loss(self):
        # 三个目标分别为同集合异序、仅两次相同、三次互异。ID 跨目标有意复用。
        a = np.arange(10)
        b = np.r_[1:11]
        c = np.r_[2:12]
        results = [dict(lists=np.stack(t), valid=np.ones(3, bool), rho=np.zeros(3))
                   for t in ((a, a, a), (a[::-1], b, b), (a, b, c))]
        groups = repeat3(results, np.array([0, 0, 1]))
        g = groups["all"]
        self.assertEqual((g["all_same"], g["pairwise_distinct"]), (1, 1))
        self.assertEqual(g["selected_once_twice_thrice"], [3, 3, 27])
        self.assertEqual(g["replacements"], 6)
        self.assertEqual(groups["r0"]["pairwise_distinct"], 0)
        forward, reverse = g["directions"][:2]
        self.assertEqual((forward["lost_top5"], forward["lost_first"]), (2, 2))
        self.assertEqual((reverse["lost_top5"], reverse["lost_first"]), (0, 0))
        self.assertAlmostEqual(forward["rate_lost_top5"], 2/3)

    def test_lds_and_list_denominators(self):
        results = [dict(lists=np.tile(np.arange(10), (3, 1)), valid=np.ones(3, bool),
                        rho=np.array([np.nan, v, 0.])) for v in (0., .3, .6)]
        results[1]["lists"][1] = -1
        results[1]["valid"][1] = False
        groups = repeat3(results, np.array([1, 1, 2]))
        json.dumps(groups, allow_nan=False)
        a, empty = groups["all"], groups["r0"]
        self.assertEqual((a["lists"], a["lds_valid"]), (2, 2))
        self.assertAlmostEqual(a["lds_abs"]["mean"], .2)
        self.assertAlmostEqual(a["lds_abs"]["p90"], .36)
        self.assertIsNone(empty["lds_abs"]["p90"])
        self.assertIsNone(empty["mean_replaced"])
        with self.assertRaises(ValueError):
            repeat3(results, np.array([0, 1]))
        results[0]["lists"][0, 0] = 1
        with self.assertRaises(ValueError):
            repeat3(results, np.array([0, 1, 2]))

    def test_mismatched_projection_seed(self):
        record = dict(name="A1", projection=dict(proj_dim=512, proj_seed=2))
        checks = dict(runs={"A1": {"capture": record}})
        with patch("history004.read", return_value=record):
            with self.assertRaisesRegex(ValueError, "投影种子"):
                read_projection(1, checks, {}, {})


if __name__ == "__main__":
    unittest.main()
