"""合成探索 ID，不需要下载或读取实验数据。"""
import unittest

import numpy as np

from bind003 import check_targets
from capture002 import array_hash


class BoundTargets(unittest.TestCase):
    def setUp(self):
        self.ids = np.arange(299, dtype=np.int64)
        self.explore = np.ones(299, dtype=bool)
        self.expected = array_hash(self.ids)

    def test_every_holdout_rejected_even_for_sorted_299(self):
        check_targets(self.ids, self.explore, self.expected)
        for holdout in range(299, 500):
            ids = self.ids.copy()
            ids[-1] = holdout
            with self.subTest(holdout=holdout), self.assertRaises(ValueError):
                check_targets(ids, self.explore, self.expected)
        with self.assertRaises(ValueError):
            check_targets(np.arange(500), np.ones(500, bool), self.expected)

    def test_invalid_order_duplicate_or_flag(self):
        for pair in ((1, 0), (1, 1)):
            ids = self.ids.copy()
            ids[:2] = pair
            with self.subTest(pair=pair), self.assertRaises(ValueError):
                check_targets(ids, self.explore, array_hash(ids))
        self.explore[10] = False
        with self.assertRaises(ValueError):
            check_targets(self.ids, self.explore, self.expected)
