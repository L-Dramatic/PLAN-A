"""011 无真实训练的合成核验。"""
from itertools import permutations, product
import unittest

import numpy as np
import torch

from freeze010 import delete
from freeze011 import aligned, design, initial
from metrics011 import decision, opposite, panel, protocol, ratio
from summarize011 import analyze
from train010 import fresh, verify_repeat


class Tests011(unittest.TestCase):
    def test_last(self):
        for k in (2, 3):
            c, f = delete(np.array([2, 0, 3, 1]), k)
            np.testing.assert_array_equal(c, f)

    def test_orders(self):
        p = design(np.arange(5000) % 10)
        for i, seq in enumerate(p["base"]):
            for j, identity in enumerate(p["ids"]):
                c, f = p["orders"][i, j]
                np.testing.assert_array_equal(c, seq[seq != identity])
                np.testing.assert_array_equal(f, np.where(seq == identity, seq[-1], seq)[:-1])

    def test_pair(self):
        rec = dict(init="a", trace="b")
        verify_repeat([rec, rec])
        for k in rec:
            with self.assertRaises(ValueError):
                verify_repeat([rec, {**rec, k:"different"}])

    def test_seed(self):
        def factory(_):
            return torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Dropout(.1), torch.nn.Dropout(.1))
        for r in (0, 11):
            self.assertEqual(initial(21110+r, factory), fresh(1100+r, factory)[2])
            self.assertNotEqual(initial(21110+r, factory), initial(21111+r, factory))

    def test_alignment(self):
        d = dict.fromkeys(("train_id", "target_id", "train_label", "label", "group"), np.arange(5))
        for key in d:
            with self.assertRaises(ValueError):
                aligned(d, {**d, key:d[key][::-1]})

    def test_columns(self):
        a = np.array([[0, 1, 2, 1, 0], [1, 1, 2, np.inf, 0], [2, 1, 0, 0, 1e-14]])
        b = np.array([[2, 2, 2, 1, 1], [0, 0, 2, 0, 0], [0, 1, 0, 0, 0]])
        x, z, m, info = panel(a, b)
        self.assertEqual(m.tolist(), [True, False, True, False, False])
        self.assertEqual(info["identical"], 1)
        for same in (b, b*0):
            with self.assertRaises(ValueError):
                panel(same, same)

    def test_zero_missing_projection(self):
        rng = np.random.default_rng(47)
        a, b, *_ = panel(*rng.normal(size=(2, 20, 4)))
        y = rng.normal(size=(2, 12, 20, 4))
        y[1, 4, :, 0] = 1
        rows, detail, info = analyze("negative_log_odds", y, a, b)
        self.assertEqual((rows[0]["targets"], rows[0]["pearson_n"]), (4, 3))
        self.assertEqual(len(detail), 24)
        self.assertLess(info["pearson"]["repeat"]["identity_error"], 1e-12)
        self.assertEqual(info["reversals"]["F"]["target"]["n"], 66*3)
        self.assertIsNone(ratio(1, 0))
        self.assertEqual(analyze("negative_log_odds", y*0, a, b)[2]["decision"]["lower_variance"], "pending")
        with self.assertRaises(ValueError):
            analyze("CE", y[:, :-1], a, b)
        y[0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            protocol(y[0], a, b)

    def test_enumeration(self):
        rng = np.random.default_rng(13)
        a, b, *_ = panel(*rng.normal(size=(2, 3, 2)))
        y = rng.normal(size=(3, 3, 2))
        ref = protocol(y, a, b)
        variances = []
        for perms in product(permutations(range(3)), repeat=3):
            sample = np.stack([y[list(perm), j] for j, perm in enumerate(perms)], 1)
            g = ((a-b)*sample).sum(1)
            np.testing.assert_allclose(g.mean(0), ref["g"].mean(0), atol=1e-14)
            variances.append(g.var(0, ddof=1).mean())
        self.assertEqual(len(variances), 216)
        self.assertAlmostEqual(np.mean(variances), ref["shuffle"])
        self.assertAlmostEqual(ref["V"]-np.mean(variances), ref["off"])

    def test_common_shift(self):
        x = np.array([[-.5], [-.5], [.5], [.5]])
        p = protocol(np.arange(4.)[:, None, None]+np.arange(4.)[None, :, None], x, -x)
        self.assertEqual(p["V"], 0)
        self.assertGreater(p["shuffle"], 0)
        self.assertAlmostEqual(p["off"], -p["shuffle"], places=13)

    def test_ties(self):
        self.assertEqual(opposite(np.array([0, 0, 1, -1]), np.array([0, 1, -1, -1])),
                         dict(n=4, opposite=1, same=1, one_tie=1, both_tie=1))

    def test_gate(self):
        for r, side, v in [(1.5, "F", [2, 1]), (1/1.5, "C", [1, 2])]:
            self.assertEqual(decision(r, [r]*12, v, v), (side, True))
            self.assertEqual(decision(r, [r]*12, v, v[::-1]), (side, False))
            self.assertEqual(decision(r, [r]*11+[1], v, v), ("stop", False))
            self.assertEqual(decision(np.nextafter(r, 1), [r]*12, v, v), ("stop", False))
            for invalid in ([r]*11, [r]*11+[None], [r]*11+[0]):
                self.assertEqual(decision(r, invalid, v, v), ("pending", False))
