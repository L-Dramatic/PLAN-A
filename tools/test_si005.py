"""第五轮 SI 离线测试，仅使用合成数据。"""
import json
import unittest
from unittest.mock import patch

import numpy as np

from si005 import COARSE, FINE, indicators, partition, select


class FoldTests(unittest.TestCase):
    def test_units_sorted_and_alternating_with_size_tiebreak(self):
        ids = np.array([50, 10, 20, 90, 25, 70, 1, 80, 8, 3, 12, 2, 58, 32, 15, 60])
        labels = np.array([0] * 9 + [1] * 7)
        pairs = np.array([[0, 1], [4, 5], [2, 3], [13, 14], [11, 12], [9, 10]])
        fold = partition(ids, labels, pairs)
        self.assertEqual(fold.dtype, np.uint8)
        # 0 类单例 1、8、80 从 0 开始。0 类配对从 1 开始，按最小 ID 10、20、25 排。
        # 1 类单例补到等大，再将最小 ID 为 2 的配对给 0。
        np.testing.assert_array_equal(fold, [1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(fold[pairs[:, 0]], fold[pairs[:, 1]])
        order = np.argsort(ids)
        other = partition(ids[order], labels[order], np.argsort(order)[pairs[::-1, ::-1]])
        np.testing.assert_array_equal(other, fold[order])

    def test_wrong_column_or_repeated_id(self):
        ids, labels = np.array([1, 3, 5, 7]), np.array([0, 0, 1, 1])
        for p in ([[0, 2]], [[1, 3]], [[5, 7]], [[0, 1], [0, 1]]):
            with self.subTest(p=p), self.assertRaises(ValueError):
                partition(ids, labels, np.array(p))
        with self.assertRaises(ValueError):
            partition(np.array([1, 1, 5, 7]), labels, np.array([[0, 1]]))


class SITests(unittest.TestCase):
    def test_spectral_formula_matches_three_solves_and_rescaling(self):
        rng = np.random.default_rng(805)
        x, z = rng.standard_normal((23, 6)), rng.standard_normal((7, 6))
        grid = np.array([0., 1e-5, .02, .3, 50.])
        kernels, xis = [], []
        for c in (1., .37):
            a, b = c * x, c * z
            g = a.T @ a
            d, v = np.linalg.eigh(g)
            xi = indicators(d, b @ v, grid * c**2)
            current = []
            for j, lam in enumerate(grid * c**2):
                h = g + lam * np.eye(len(d))
                current.append(b @ np.linalg.solve(h, a.T))
                y, moments = b.T, []
                for _ in range(3):
                    y = np.linalg.solve(h, y)
                    moments.append(np.diag(b @ g @ y))
                t1, t2, t3 = moments
                np.testing.assert_allclose(xi[:, j], t2 / np.sqrt(t1 * t3), rtol=1e-12)
            kernels.append(current)
            xis.append(xi)
        np.testing.assert_allclose(kernels[0], kernels[1], atol=1e-13, rtol=1e-12)
        np.testing.assert_allclose(xis[0], xis[1], rtol=1e-12)

    @staticmethod
    def inputs():
        d = np.geomspace(1e-5, 2., 2048)
        u = np.random.default_rng(901).standard_normal((299, 2048))
        fold = (np.arange(len(u)) % 2).astype(np.uint8)
        return d, u, fold

    def test_opposite_fold_independence_and_zero_exclusion(self):
        d, u, fold = self.inputs()
        u[0] = 0
        before = select(d, u, fold)
        json.dumps(before, allow_nan=False)
        self.assertEqual(len(before), 88)
        unchanged = [x for x in before if x["calibration_fold"] == 0]
        u[fold == 1] = 0
        u[1, 1] = 1.
        after = select(d, u, fold)
        self.assertEqual(unchanged, [x for x in after if x["calibration_fold"] == 0])
        self.assertTrue(all(x["excluded_zero"] == 1 and x["n_calibration"] == 149 for x in unchanged))
        self.assertTrue(all(x["excluded_zero"] == 148 and x["n_calibration"] == 1
                            for x in after if x["calibration_fold"] == 1))
        np.testing.assert_array_equal(COARSE, [0, 1e-5, 1e-4, 1e-3, .01, .1, 1, 10, 100, 1000])
        np.testing.assert_allclose(np.diff(np.log10(FINE[1:])), .25)
        for method, grid in (("SI", COARSE), ("SI-fine", FINE)):
            rows = [x for x in unchanged if x["method"] == method]
            means = indicators(d, u[2::2], grid).mean(axis=0)
            np.testing.assert_allclose([x["mean_xi"] for x in rows], means, atol=1e-14)
            chosen, = [x for x in rows if x["selected"]]
            lam = grid[np.argmin(abs(means - .5))]
            self.assertEqual(chosen["lambda_value"], lam)
            self.assertAlmostEqual(chosen["df"], float((d / (d + lam)).sum()), places=10)
        u[1] = 0
        with self.assertRaises(ValueError):
            select(d, u, fold)

    def test_exact_distance_tie_prefers_lower_endpoint(self):
        d, u, fold = self.inputs()
        # 二进制可精确表示的均值，0.25 和 0.75 到目标距离完全相等。
        with patch("si005.indicators", return_value=np.array([[.25] + [.75] * 33])):
            chosen = [r for r in select(d, u, fold) if r["selected"]]
        self.assertEqual(len(chosen), 4)
        self.assertTrue(all(r["lambda_value"] == 0 and r["boundary"] for r in chosen))

    def test_invalid_spectrum_projection_grid_and_length(self):
        for d, u, grid in (([1, 0], [[1, 1]], [0]), ([1], [[np.nan]], [0]),
                           ([1], [[0]], [0]), ([1], [[2]], [2, 2])):
            with self.assertRaises(ValueError):
                indicators(d, u, grid)
        d, _, _ = self.inputs()
        with self.assertRaises(ValueError):
            select(d, np.ones((500, 2048)), np.zeros(500, np.uint8))
