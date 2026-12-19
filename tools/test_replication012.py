"""012 合成测试。无真实训练、下载或外部文件依赖。"""
from itertools import permutations
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import torch

from capture002 import array_hash
from diagnostics012 import (class_orders, diagnose, exchange, halves, references,
                            split, target_covariance)
from freeze011 import initial
from freeze012 import pair, select
from metrics011 import decision, panel
from summarize012 import verdict
from train010 import fresh, verify_repeat
from train012 import execute


class Tests012(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(481)
        self.labels = np.array([1, 0, 1, 0])
        self.a, self.b, *_ = panel(*self.rng.normal(size=(2, 4, 5)))
        self.v = self.a-self.b
        self.y = self.rng.normal(size=(2, 12, 4, 5))

    def test_panel_exclusion(self):
        labels = np.tile(np.arange(10), 10)
        old = np.arange(20)
        ids = select(labels, old)
        rng = np.random.default_rng(12000)
        ref = np.sort(np.concatenate([rng.choice(np.arange(k+20, 100, 10), 2, replace=False)
                                      for k in range(10)]))
        self.assertEqual(array_hash(ids), array_hash(ref))
        self.assertEqual(array_hash(ids), array_hash(select(labels, old[::-1])))
        np.testing.assert_array_equal(np.bincount(labels[ids]), [2]*10)
        self.assertFalse(set(old) & set(ids))

    def test_lookup_and_last(self):
        seq = np.array([2, 3, 0, 1])
        c, f = pair(seq, 3)
        np.testing.assert_array_equal(c, [2, 0, 1])
        np.testing.assert_array_equal(f, [2, 1, 0])
        for last in (1, 0):
            np.testing.assert_array_equal(*pair(seq, last))
        with self.assertRaises(ValueError):
            pair(seq, 9)

    def test_offset(self):
        def factory(_):
            return torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Dropout(.1), torch.nn.Dropout(.1))
        for r in (0, 11):
            self.assertEqual(initial(22110+r, factory), fresh(2100+r, factory)[2])
            self.assertNotEqual(initial(22110+r, factory), initial(21110+r, factory))
        with TemporaryDirectory() as tmp, patch("train012.fit", side_effect=RuntimeError) as fit:
            folder = Path(tmp)/"sample"
            with self.assertRaises(RuntimeError):
                execute(folder, dict(reuse=False, seed=22121, r=11), None, None, None)
            fit.assert_called_once_with(2111, None, None)
            self.assertTrue((folder/"failure.json").exists())
            with self.assertRaises(FileExistsError):
                execute(folder, {}, None, None, None)
            fit.assert_called_once()

    def test_pairing(self):
        row = dict(init="a", trace="b")
        verify_repeat([row]*40)
        for k in row:
            with self.assertRaises(ValueError):
                verify_repeat([row]*39+[{**row, k:"different"}])

    def test_bad_columns(self):
        a = self.a.copy()
        a[:, 0] = 0
        a[0, 1] = np.inf
        a[:, 2] *= 1e-14
        _, _, m, _ = panel(a, self.b)
        self.assertEqual(m.tolist(), [False]*3+[True]*2)
        self.y[0, 3, :, 0] = 0
        rows, diag = diagnose(self.y, self.a, self.b, self.labels)
        self.assertEqual([r["n"] for r in rows], [5, 4, 4])
        self.assertEqual(diag["pearson_n"], 4)
        _, blank = diagnose(self.y*0, self.a, self.b, self.labels)
        self.assertEqual(blank["pearson_n"], 0)

    def test_missing(self):
        for z in (self.y[:, :-1], self.y*np.nan):
            with self.assertRaises(ValueError):
                diagnose(z, self.a, self.b, self.labels)
        with self.assertRaises(ValueError):
            list(class_orders([0, 0, 0, 1]))

    def test_gate(self):
        for r, side, p in [(1.50, "F", [2, 1]), (2/3, "C", [1, 2])]:
            x, ok = decision(r, [r]*12, p, p)
            self.assertEqual(x, side)
            self.assertEqual(verdict(dict(decision=dict(lower_variance=x, recommend_independent_panel=ok)))
                             ["all_three"], side == "F")
            self.assertFalse(decision(r, [r]*12, p, [None, None])[1])
            self.assertFalse(decision(r, [r]*12, p, p[::-1])[1])
            self.assertEqual(decision(r, [1]+[r]*11, p, p)[0], "stop")
            self.assertEqual(decision(r, [r]*11, p, p)[0], "pending")
            self.assertEqual(decision(None, [r]*12, p, p)[0], "pending")

    def test_all_24(self):
        for w in self.y:
            z = w-w.mean(1, keepdims=True)
            for data in (z, z/np.linalg.norm(z, axis=1, keepdims=True)):
                ref = references(data, self.v)
                obs = [(data*self.v[list(p)]).sum(1).var(0, ddof=1).mean()
                       for p in permutations(range(4))]
                self.assertEqual(len(obs), 24)
                np.testing.assert_allclose(ref[:2], [obs[0], np.mean(obs)])

    def test_four_swaps(self):
        orders = [(0, 1, 2, 3), (2, 1, 0, 3), (0, 3, 2, 1), (2, 3, 0, 1)]
        np.testing.assert_array_equal(list(class_orders(self.labels)), orders)
        ref = [((self.y*self.a[list(p)]).sum(2)-(self.y*self.b[list(p)]).sum(2))
               .var(1, ddof=1).mean(1) for p in orders]
        np.testing.assert_allclose(exchange(self.y, self.v, self.labels), ref)

    def test_shift_and_projection(self):
        shifted = self.y+self.rng.normal(size=(2, 12, 1, 5))*7
        rows, extra = diagnose(self.y, self.a, self.b, self.labels)
        other, _ = diagnose(shifted, self.a, self.b, self.labels)
        for first, second in zip(rows, other):
            np.testing.assert_allclose(list(first.values())[1:], list(second.values())[1:], atol=1e-12)
        self.assertFalse(np.allclose((self.v*shifted).var(1, ddof=1).sum(1).mean(1),
                                     extra["shifted_shuffle"]))

    def test_cross_targets(self):
        d = self.rng.normal(size=(2, 12, 5))
        info = target_covariance(d)
        for key, x in zip("CF", d):
            expected = np.sum((x-x.mean(0)).sum(1)**2)/11/25
            self.assertAlmostEqual(expected, info[key]["P_over_n"]+info[key]["off"])
        self.assertIsNone(target_covariance(np.stack([d[0], d[0]]))["share"]["off"])

    def test_halves(self):
        groups = halves()
        self.assertEqual(len(set(groups)), 462)
        for i, j in groups:
            self.assertIn(0, i)
            self.assertFalse(set(i) & set(j))
            self.assertEqual(set(i+j), set(range(12)))
        y = self.y
        y[:, 3:6, :, 0] = -y[:, :3, :, 0]
        z = y-y.mean(2, keepdims=True)
        d = (self.v*z).sum(2)/np.linalg.norm(z, axis=2)
        info = split(y, self.v, d)
        self.assertEqual((info["original"], info["common"]), (5, 4))
        for side, x in zip("CF", d):
            self.assertAlmostEqual(info["d_first"][side]["half_mse"], x[:, 1:].mean(1).var(ddof=1)/6)
            self.assertEqual(info["y_first"][side]["n"], 462)
