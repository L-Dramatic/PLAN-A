"""CPU 离线核验，不访问真实缓存。"""
import unittest

import numpy as np

from verify002 import compare_subsets, frozen_pairs


class TestVerify002(unittest.TestCase):
    def test_sets_ignore_row_and_member_order(self):
        half = np.array([[1, 0], [3, 1]])
        panel = np.array([[2, 3], [0, 1], [0, 3]])
        result = compare_subsets(half, panel, n=4)
        self.assertEqual(result["equal"], [[0, 1]])
        self.assertEqual(result["complementary"], [[0, 0]])
        self.assertEqual(result["comparisons"], 6)

    def test_invalid_id_or_duplicate_sets_fail(self):
        for bad in ([[0, 4]], [[-1, 2]], [[1, 1]], [[0, 1], [1, 0]], [[0.1, 0.2]]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                compare_subsets(np.array([[1, 0]]), np.array(bad), n=4)

    def test_direction_and_order(self):
        def row(method, i, j, common="1"):
            return dict(method=method, i=i, j=j, common=common)

        rows = [row("a", 8, 2), row("a", 1, 4), row("a", 3, 5, "0"),
                row("b", 1, 4), row("b", 8, 2)]
        result = frozen_pairs(rows, ("a", "b"), 2)
        self.assertEqual(result.tolist(), [[8, 2], [1, 4]])
        with self.assertRaises(ValueError):
            frozen_pairs(rows[:-1] + [row("b", 2, 8)], ("a", "b"), 2)
        with self.assertRaises(ValueError):
            frozen_pairs([row("a", 1, 2), row("a", 2, 5)], ("a",), 2)
