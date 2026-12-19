"""第 007 轮离线合成检验，无需权重。"""
from itertools import combinations, permutations as orders
import unittest

import numpy as np

from bind003 import check_targets
from capture002 import array_hash
from capture006 import score
from factorial002 import topk
from freeze007 import check_axes, permutations
from metrics007 import decision
from weights007 import controls, permute, pooled


class Tests(unittest.TestCase):
    def test_axis_and_holdout(self):
        q = np.random.default_rng(7).random((10, 5000), dtype=np.float32)
        train, target = np.arange(5000), np.arange(299)
        pin = dict(model_ids=list(range(10)), q_sha256=array_hash(q))
        args = dict(train_id=train, target_id=target)
        check_axes(list(range(10)), q, train, target, pin, args)
        for v in [(q[::-1], train, target), (q[:, ::-1], train, target),
                  (q, train[::-1], target), (q, train, target[::-1])]:
            with self.assertRaises(ValueError):
                check_axes(list(range(10)), *v, pin, args)
        for j in range(299, 500):
            with self.assertRaises(ValueError):
                check_targets(np.r_[target[:-1], j], np.ones(299, bool), array_hash(target))

    def test_fallback_equal_and_group_isolation(self):
        q = np.tile(np.arange(10, dtype=np.float32)[:, None]/10, (1, 4))
        h = np.arange(10)[:, None] < [0, 10, 5, 2]
        base = np.full(4, .45000005, np.float32)
        a, b = controls(q, h, base)
        np.testing.assert_array_equal(a[:3], base[:3])
        np.testing.assert_array_equal(b[:2], base[:2])
        np.testing.assert_allclose(b[2:], [.7, .55])
        self.assertAlmostEqual(float(a[-1]), .3)
        controls(1-q, ~h, 1-base)
        np.testing.assert_array_equal(controls(q, h, base)[0], a)
        for bad in (h.T, h.astype(int)):
            with self.assertRaises(ValueError):
                controls(q, bad, base)

    def test_permutation_structure_and_mean(self):
        h = np.roll(np.eye(4, dtype=bool), 1, axis=0)
        q = np.arange(16, dtype=np.float32).reshape(4, 4)/16
        baseline = q.mean(0)
        samples = []
        for order in orders(range(4)):
            new = permute(h, np.array(order))
            np.testing.assert_array_equal(new.astype(int).T @ new, h.astype(int).T @ h)
            np.testing.assert_array_equal(new.sum(1), h.sum(1))
            samples.append(controls(q, new, baseline)[0])
        np.testing.assert_allclose(np.mean(samples, axis=0, dtype=float), baseline, atol=1.e-7)
        draws = permutations()
        self.assertEqual(draws.shape, (99, 2, 10))
        rng = np.random.Generator(np.random.PCG64(7007))
        for p in draws.reshape(-1, 10):
            np.testing.assert_array_equal(p, rng.permutation(10))

    def test_uniform_splits_and_constant_H(self):
        for n in (4, 6):
            q = np.random.default_rng(n).random((n, 5))
            h = q > .4
            h[:, 0] = True
            z = h-h.mean(0)
            fit = np.stack([np.linalg.lstsq(x[:, None], y-y.mean(), rcond=None)[0][0]*x
                            for x, y in zip(z.T, q.T)]).T
            result = pooled(q, h)
            for a, key in ((q, "mean_split_mse"), (fit, "mean_fitted_mse")):
                diffs = []
                for s in combinations(range(n), n//2):
                    side = np.isin(np.arange(n), s)
                    diffs.append(a[side].mean(0)-a[~side].mean(0))
                self.assertAlmostEqual(float(np.mean(np.square(diffs))), result[key])
                self.assertEqual(result["coefficient"], 4/(n*(n-1)))
            self.assertIsNone(pooled(np.ones_like(q), h)["ratio"])

    def test_k_immutable_tie(self):
        k = np.ones((1, 11), np.float32)
        k[0, -1] = 2
        before = k.copy()
        x = score(k, np.ones(11, np.float32))
        ids, valid, tie = topk(x, np.arange(11)[::-1], np.zeros(11), np.zeros(1))
        self.assertTrue(valid[0] and tie[0])
        np.testing.assert_array_equal(ids[0], np.arange(10))
        np.testing.assert_array_equal(k, before)

    def test_joint_gate(self):
        row = dict(comparison="primary", method="Balanced", scope="all", n_lists=299, n_lds=298,
                   n_pairs=111, delta_T=-.5, delta_DQ=-.5, delta_cross_different=-.01,
                   delta_lds_A=-.01, delta_lds_B=-.01, delta_gap_A=-.25, delta_gap_B=0, delta_gap_cross=0)
        rows = [row, *[dict(row, scope="omit") for _ in range(4)],
                dict(row, comparison="out_vs_balanced", method="Out", delta_T=.25)]
        wins = dict(T=95, DQ=95)
        a = decision(rows, wins)
        self.assertEqual(a["primary"]["status"], "candidate")
        self.assertEqual(a["alternative"]["status"], "out_sufficient")
        rows[1]["delta_DQ"] = 0.
        self.assertEqual(decision(rows, wins)["primary"]["failed"], ["omit_DQ"])
        row["n_lds"] = 297
        self.assertEqual(decision(rows, wins)["primary"]["status"], "pending")
