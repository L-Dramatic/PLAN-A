"""不调用 CUDA 的归一化、秩、自由度与缓存约束测试。"""
import unittest

import numpy as np

from basis004 import verify_meta
from bind003 import check_targets
from capture002 import array_hash
from capture_dattri import COMMIT
from factorial002 import topk
from replay003 import replay, running_mean
from solve004 import ridge_lambda, slices, spectrum


def kernel(x, z, reg=0.):
    return z @ np.linalg.solve(x.T @ x + reg * np.eye(x.shape[1]), x.T)


class SolveTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(9)
        self.x = rng.normal(size=(40, 16))
        self.z = rng.normal(size=(7, 16))

    def test_shared_contiguous_columns_and_both_sides(self):
        parts = slices(self.x, self.z, 4)
        for j, (x, z) in enumerate(parts):
            np.testing.assert_array_equal(x, self.x[:, j*4:j*4+4])
            np.testing.assert_array_equal(z, self.z[:, j*4:j*4+4])
            np.testing.assert_allclose(kernel(2*x, 2*z), kernel(x, z))
            np.testing.assert_allclose(kernel(2*x, z), kernel(x, z)/2)
        for x, z in ((self.x, self.z[:, :-1]), (self.x[:8], self.z),
                     (self.x.astype(np.float32), self.z)):
            with self.assertRaises(ValueError):
                slices(x, z, 4)

    def test_equal_trace_different_solutions(self):
        x = self.x
        _, d, info = spectrum(x)
        self.assertEqual(info["rank32"], 16)
        lam = ridge_lambda(d, 4)
        self.assertGreater(lam, 0.)
        blocks = [kernel(a, a) for a, _ in slices(x, self.z, 4)]
        split = np.mean(blocks, axis=0)
        ridge = kernel(x, x, lam)
        for matrix in [*blocks, split, ridge]:
            self.assertAlmostEqual(np.trace(matrix), 4.)
        self.assertAlmostEqual(np.trace(kernel(x, x)), 16.)
        self.assertFalse(np.allclose(split, ridge))
        for bad in ([1., 2., 3., 4.], [-1., 2., 3., 4., 5.], [np.nan]*6):
            with self.assertRaises(ValueError):
                ridge_lambda(bad, 4)

    def test_rank_and_cpu_recheck(self):
        x = self.x.copy()
        x[:, -1] *= 1.e-8
        _, _, rec = spectrum(x)
        self.assertTrue(rec["svd_recheck"])
        self.assertEqual((rec["rank32"], rec["rank64"]), (15, 16))
        x[:, -1] = 0
        with self.assertRaises(ValueError):
            spectrum(x)

    def test_id_and_seed_gate(self):
        ids = np.arange(0, 299, dtype=np.int64)
        selected = np.ones(299, bool)
        check_targets(ids, selected, array_hash(ids))
        with self.assertRaises(ValueError):
            check_targets(np.r_[ids[:-1], 499], selected, array_hash(ids))
        binding = dict(references={"A": dict(checkpoints_sha256=["a", "b"])},
                       metadata_sha256={"target_id": array_hash(ids)}, projection=dict(proj_type="normal"))
        rec = dict(group="A", refs=["a", "b"], ensemble_id=list(range(10)),
                   metadata=binding["metadata_sha256"], run_seed=0, train_batches=[500]*10,
                   test_batches=[299], dtype="float32", formula="SS", eval=True, dattri=COMMIT,
                   projection=dict(proj_type="normal", proj_seed=101, proj_dim=2048))
        verify_meta(rec, "A", 101, 2048, binding)
        for group, seed, width in (("A", 102, 2048), ("A", 101, 512), ("B", 101, 2048)):
            with self.assertRaises(ValueError):
                verify_meta(rec, group, seed, width, binding)

    def test_q_after_kernel_mean(self):
        k = np.zeros((10, 7, 40), dtype="f")
        k[:5] = 1.
        q = np.zeros((10, 40), dtype="f")
        q[5:] = 1.
        np.testing.assert_allclose(replay(k, running_mean(q)), .25)
        self.assertFalse(running_mean(k * q[:, None]).any())

    def test_same_label_ties_zero_and_nonfinite(self):
        ids = np.arange(12)[::-1]
        x = np.r_[99., np.arange(10., 1., -1), 1., 1.]
        scores = np.stack((x, x*0, x), axis=1)
        scores[-1, 2] = np.nan
        lists, valid, ties = topk(scores, ids, np.r_[1, np.zeros(11)], np.zeros(3))
        self.assertEqual(valid.tolist(), [True, False, False])
        self.assertEqual(ties.tolist(), [True, False, False])
        self.assertEqual(lists[0, -1], 0)
        self.assertNotIn(11, lists[0])


if __name__ == "__main__":
    unittest.main()
