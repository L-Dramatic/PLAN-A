"""Tests for data invariants only. No models, PyTorch, or downloads required."""
import unittest

import numpy as np

from capture_dattri import check_panel, difficulty, groups_of, split_groups


class TestCapture(unittest.TestCase):
    def test_split_is_groupwise_balanced_and_order_invariant(self):
        groups = groups_of(np.arange(11, dtype=np.uint8)[:, None])
        groups[-1] = groups[-2]
        labels = np.array([0]*5+[1]*6)
        keep = split_groups(groups, labels, "fixture")
        self.assertEqual(keep[-1], keep[-2])
        self.assertEqual(np.unique(groups[keep]).size, 6)
        np.testing.assert_array_equal(keep, split_groups(groups[::-1], labels[::-1], "fixture")[::-1])
        labels[-1] = 0
        with self.assertRaises(ValueError):
            split_groups(groups, labels, "fixture")

    def test_runner_is_best_nontrue_even_on_error(self):
        z = np.zeros((2, 10), dtype="float32")
        z[:, 7] = [5, -2]
        z[:, 2] = [2, 4]
        m, r = difficulty(z, np.array([7, 7]))
        np.testing.assert_array_equal(m, [3, -6])
        np.testing.assert_array_equal(r, [2, 2])
        self.assertEqual(z[0, 7], 5)

    def test_panel_integrity(self):
        ix = np.arange(2500)[None, :] + np.arange(50)[:, None]
        truth = np.zeros((50, 500))
        check_panel(ix, truth)
        for bad in [ix[:, :-1], ix.astype(float), ix+5000, np.repeat(ix[:1], 50, axis=0)]:
            with self.assertRaises(ValueError):
                check_panel(bad, truth)
        ix[0, 0] = ix[0, 1]
        with self.assertRaises(ValueError):
            check_panel(ix, truth)


if __name__ == "__main__":
    unittest.main()
