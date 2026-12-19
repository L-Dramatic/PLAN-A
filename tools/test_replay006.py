"""仅合成输入。核列、模型/掩码次序、随机数与留出目标隔离。"""
import importlib.util
import unittest

import numpy as np

from basis004 import SEEDS
from bind003 import check_targets
from capture002 import array_hash
from capture006 import score
from forward006 import aggregate, batches_q
from freeze006 import mask_seed
from replay003 import running_mean
from replay006 import crossed


class ReplayTests(unittest.TestCase):
    def test_train_columns_and_zero_not_divided(self):
        k = np.array([[1, 2, 3], [-1, 5, 4]], np.float32)
        q = np.array([.5, 0, 1], np.float32)
        raw = k.copy()
        np.testing.assert_array_equal(score(k, q), [[.5, -.5], [0, 0], [3, 4]])
        other = np.array([1, .5, 0], np.float32)
        np.testing.assert_array_equal(score(k, other), [[1, -1], [1, 2.5], [0, 0]])
        np.testing.assert_array_equal(k, raw)
        for invalid in (q[:, None], q[:-1], q * 2):
            with self.assertRaises(ValueError):
                score(k, invalid)

    def test_four_cells_and_id_tie(self):
        data = dict(train_label=np.zeros(13), train_id=np.arange(13), label=np.zeros(1))
        k = {"A": np.arange(1, 14), "B": np.arange(13, 0, -1)}
        kernels = {g: {s: x[None, :].astype(np.float32) for s in SEEDS} for g, x in k.items()}
        q = {"A": np.ones(13, np.float32), "B": np.array([1]*5 + [0]*8, np.float32)}
        before = [array_hash(x) for g in kernels.values() for x in g.values()]
        cells = crossed(kernels, q, data)
        for s in SEEDS:
            for key, expected in (("AA", range(12, 2, -1)), ("BB", range(10)),
                                  ("AB", [4, 3, 2, 1, 0, 5, 6, 7, 8, 9]), ("BA", range(10))):
                np.testing.assert_array_equal(cells[key][s]["lists"][0], list(expected))
            self.assertTrue(cells["AB"][s]["ties"][0])
        self.assertEqual(before, [array_hash(x) for g in kernels.values() for x in g.values()])

    def test_no_other_target(self):
        ids = np.arange(299)
        for t in range(299, 500):
            with self.assertRaises(ValueError):
                check_targets(np.r_[ids[:-1], t], np.ones(299, bool), array_hash(ids))

    def test_d1_d10_order_is_not_interchangeable(self):
        x = np.random.default_rng(6).random((2, 20, 10, 17), dtype=np.float32)
        y = aggregate(x)
        for r in (0, 1):
            for g, begin in (("A", 0), ("B", 10)):
                block = x[r, begin:begin+10]
                self.assertEqual(len(y), 22)
                for d in range(10):
                    np.testing.assert_array_equal(y[r, d][g], running_mean(block[:, d]))
                expect = running_mean(np.stack([running_mean(m) for m in block]))
                np.testing.assert_array_equal(y[r, 10][g], expect)
                self.assertFalse(np.array_equal(expect, running_mean(running_mean(block))))
        changed = x.copy()
        changed[0, :10, 0, :] = 0.
        new = aggregate(changed)
        np.testing.assert_array_equal(new[0, 10]["B"], y[0, 10]["B"])
        np.testing.assert_array_equal(new[0, 1]["A"], y[0, 1]["A"])
        self.assertFalse(np.array_equal(new[0, 10]["A"], y[0, 10]["A"]))

    def test_mask_coordinates(self):
        coords = {mask_seed(r, i, d) for r in (0, 1) for i in range(20) for d in range(10)}
        self.assertEqual((min(coords), max(coords), len(coords)), (600000, 611909, 400))
        self.assertEqual(mask_seed(0, 10, 3), 601003)
        with self.assertRaises(ValueError):
            mask_seed(0, 20, 0)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "需要 PyTorch")
    def test_rng_restored_and_masks_not_reset_by_batch(self):
        import torch
        drop = torch.nn.Dropout(.1)
        prob = torch.func.vmap(lambda _, x: drop(x), in_dims=(None, 0), randomness="different")
        batches = [torch.ones((4, 256))]*2
        before = torch.get_rng_state()
        a = batches_q(prob, None, batches, mask_seed(0, 0, 0))
        b = batches_q(prob, None, batches, mask_seed(0, 10, 0))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertTrue(torch.equal(a, batches_q(prob, None, batches, 600000)))
        self.assertFalse(torch.equal(a, b))
        self.assertFalse(torch.equal(a[:1024], a[1024:]))
        self.assertEqual(len(torch.unique(a.reshape(8, 256), dim=0)), 8)
