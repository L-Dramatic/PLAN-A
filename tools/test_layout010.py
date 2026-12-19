"""合成测试。无实图模型训练。"""
from itertools import permutations
from collections import Counter
from pathlib import Path
import unittest

import numpy as np
import torch

from capture_dattri import verify_repo
from freeze010 import delete, design, SIZES
from metrics009 import distances
from metrics010 import analyze, contrast, decompose, gate, readouts
from train010 import batches, fresh, state, targets, verify_repeat


class Tests(unittest.TestCase):
    def test_projection(self):
        x, y = np.random.default_rng(71).normal(size=(2, 30, 4))
        lab = np.arange(30) % 4
        for labels in (None, lab):
            stats, valid, meta = decompose(x, y, 5, labels)
            self.assertTrue(valid.all())
            self.assertEqual(meta["rank"], 6 if labels is None else 5)
            design = np.repeat(np.eye(6), 5, axis=0)
            if labels is not None:
                design = np.column_stack([design, np.eye(4)[lab]])
            a, b = (v-design@np.linalg.lstsq(design, v, rcond=None)[0] for v in (x, y))
            expected = [np.corrcoef(u, v)[0, 1] for u, v in zip(a.T, b.T)]
            np.testing.assert_allclose(stats["r_W"], expected, atol=1e-13)
            np.testing.assert_allclose(stats["r"], stats["c_B"]+stats["c_W"], atol=1e-13)

    def test_zero(self):
        x = np.stack([np.arange(8)//2, np.ones(8), np.arange(8)%2], axis=1)
        v, ok, m = decompose(x, x, 2)
        self.assertEqual(ok.sum(), 2)
        self.assertTrue(np.isnan(v["r_W"][0]))
        self.assertEqual(m["common"], 1)
        self.assertEqual(decompose(x, x, 2, np.arange(8)%2)[1].sum(), 1)

    def test_all_lags(self):
        for w in (4, 5, 7):
            x = np.random.default_rng(7).normal(size=(w*2, 3))
            total = 0
            for h in range(1, w):
                d, e, _ = distances(x, np.arange(w*2)%3, h, w)
                total += (w-h)*(d-e)
            np.testing.assert_allclose(total, 0., atol=1e-12)

    def test_uniform(self):
        for n in range(3, 8):
            for k in range(n):
                c, f = Counter(), Counter()
                for perm in permutations(range(1, n)):
                    a, b = delete(np.insert(perm, k, 0), k)
                    c[tuple(a)] += 1
                    f[tuple(b)] += 1
                self.assertEqual(c, f)
                self.assertTrue(all(v == 1 for v in c.values()))

    def test_sequence(self):
        a, _ = design(np.arange(5000)%10)
        for group in a.reshape(4, 2, 4, 2, -1):
            for j in range(4):
                for seq in group[:, j].reshape(-1, 4999):
                    self.assertTrue(np.array_equal(np.sort(seq), np.sort(group[0, j, 0])))
            self.assertEqual(np.count_nonzero(group[0, 0, 0] != group[0, 1, 0]), 1)
            self.assertEqual(np.count_nonzero(group[1, 0, 0] != group[1, 1, 0]), 128)

    def test_rng_and_tail(self):
        verify_repo(Path("vendor/dattri").resolve())
        from dattri.benchmark.models.mlp import create_mlp_model
        a = torch.arange(5000)
        self.assertEqual([len(x) for x, _ in batches(a, a, np.arange(4999))], SIZES)
        def replay(mult):
            model, opt, init = fresh(0, create_mlp_model)
            masks = []
            states = [state()]
            for size in (64, 7):
                for layer, width in ((model.dropout1, 128), (model.dropout2, 64)):
                    z = layer(torch.ones(size, width)*mult)
                    masks.append(z != 0)
                states.append(state())
            return init, states, torch.cat([m.ravel() for m in masks])
        a, b = replay(1), replay(2)
        self.assertEqual(a[:2], b[:2])
        self.assertTrue(torch.equal(a[-1], b[-1]))
        self.assertEqual(len(set(a[1])), 3)
        with self.assertRaises(ValueError):
            verify_repeat([dict(init="a", trace=1), dict(init="a", trace=2)])

    def test_pairs(self):
        v = np.tile(np.arange(4.)[None, None, :, None, None], (4, 2, 1, 2, 299))
        self.assertFalse(analyze(v, "toy")[2][:, :, 2].any())
        v[:, 0, :, 0] = np.array([1, 1, 2, 2])[:, None]
        v[:, 1, :, 0] = np.array([1, 2, 1, 2])[:, None]
        self.assertTrue((analyze(v, "toy")[2][:, 0, 2] == 1).all())
        self.assertFalse(contrast(np.zeros((2, 4, 299)))[2].any())
        with self.assertRaises(ValueError):
            analyze(v[:3], "toy")

    def test_readout_and_holdout(self):
        with self.assertRaises(ValueError):
            targets(torch.zeros(500, 1, 28, 28), torch.zeros(500))
        odds, ce, _ = readouts(np.tile([1000.]+[0.]*9, (299, 1)), np.zeros(299, int))
        self.assertTrue((odds > 990).all() and (ce == 0).all())

    def test_strict_gate(self):
        self.assertTrue(all(gate([.1]*4, [0.]*4)["passed"].values()))
        self.assertFalse(gate([0.]*4, [-1.]*4)["passed"]["positive"])
        self.assertFalse(gate([1., 1., 1., -2.], [0.]*4)["passed"]["omissions"])
        self.assertFalse(gate([.09]*4, [0.]*4)["passed"]["magnitude"])
        self.assertFalse(gate([1., 1., 0., 0.], [0.]*4)["passed"]["repeats"])
        with self.assertRaises(ValueError):
            gate([1.]*3, [0.]*3)
