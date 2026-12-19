"""第 003 轮覆盖复核。仅使用合成数据。"""
import unittest

import numpy as np

from coverage003 import gap_quartiles, guard_targets, pair_columns
from verify002 import sha


class CoverageTests(unittest.TestCase):
    def test_frozen_exploration_only(self):
        ids = np.arange(299, dtype=np.int64)
        explore = np.ones_like(ids, dtype=bool)
        pinned = sha(ids.tobytes())
        guard_targets(ids, explore, pinned)
        for wrong in (ids[::-1], ids + 1, np.arange(500)):
            with self.assertRaises(ValueError):
                guard_targets(wrong, np.ones_like(wrong), pinned)
        explore[7] = False
        with self.assertRaises(ValueError):
            guard_targets(ids, explore, pinned)

    def test_old_pairs_and_exclusions_by_id(self):
        ids = np.array([7, 109, 32, 8, 64])
        rows = [dict(method="cosine", i=32, j=7, common="1"),
                dict(method="cosine", i=8, j=64, common="0")]
        frozen = np.array([[32, 7]])
        ij, matched, kept = pair_columns(ids, frozen, rows)
        np.testing.assert_array_equal(ij, [[2, 0]])
        np.testing.assert_array_equal(kept, [True, False, True, False, False])
        np.testing.assert_array_equal(matched & ~kept, [False, False, False, True, True])
        with self.assertRaises(ValueError):
            pair_columns(ids, frozen[:, ::-1], rows)
        with self.assertRaises(ValueError):
            pair_columns(ids + 1, frozen, rows)

    def test_tied_cuts_and_invalid_columns(self):
        # 同类 11 个候选，极差为 10。另一个类别的大分数不得进入分母。
        score = np.tile(np.r_[np.arange(11.), 100.][:, None], (1, 6))
        score[1] = [0, 1, 1, 1, 2, 0]
        score[:, -1] = 0
        train_label = np.r_[np.zeros(11), 1]
        common = np.arange(6) < 5
        gaps, cuts, q = gap_quartiles(score, train_label, np.zeros(6), common)
        np.testing.assert_allclose(gaps, [0, .1, .1, .1, .2, np.nan])
        np.testing.assert_allclose(cuts, [.1, .1, .1])
        np.testing.assert_array_equal(q, [1, 1, 1, 1, 4, 0])
        with self.assertRaises(ValueError):
            gap_quartiles(score, train_label, np.zeros(6), np.ones(6, bool))


if __name__ == "__main__":
    unittest.main()
