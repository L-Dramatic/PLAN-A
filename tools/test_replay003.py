"""逐模型贡献、CUDA 舍入及无效列的离线检查。"""
import unittest
import numpy as np

from replay003 import alignment, compare, evaluate, panels, replay, running_mean


class ReplayTests(unittest.TestCase):
    def test_mixed_nonzero_cleaned_values(self):
        # 三列依次为无异常、部分异常、全部异常；故意让清洗后值非零。
        o = np.arange(1, 61, dtype=np.float32).reshape(10, 3, 2)
        s = -o
        bad = np.arange(10)[:, None] < np.array([0, 3, 10])
        p = dict(panels(o, s, bad))
        for arm in ("fix_bad", "fix_finite"):
            use_s = bad if arm == "fix_bad" else ~bad
            np.testing.assert_array_equal(p[arm][use_s], s[use_s])
            np.testing.assert_array_equal(p[arm][~use_s], o[~use_s])
        self.assertFalse(p["zero"][bad].any())
        self.assertFalse(np.array_equal(p["fix_finite"], p["zero"]))
        o[bad] = 0
        p = dict(panels(o, s, bad))
        np.testing.assert_array_equal(p["zero"], p["fix_finite"])

    def test_common_q_after_ensemble_and_fixed_denominator(self):
        k = np.zeros((10, 2, 3), dtype=np.float32)
        k[0, 0, 0], k[-1, 1, 1] = 10, 20
        q = np.zeros((10, 3), dtype=np.float32)
        q[1:9, :] = 1
        correct = replay(k, running_mean(q))
        np.testing.assert_allclose(correct, [[.8, 0], [0, 1.6], [0, 0]], rtol=1e-6)
        self.assertFalse(running_mean(k * q[:, None]).any())
        with self.assertRaises(ValueError):
            replay(k, q)
        with self.assertRaises(ValueError):
            replay(k[1:], q[0])

    def test_scalar_rounding(self):
        x = np.zeros((10, 1), dtype=np.float32)
        x[-1] = 9
        self.assertEqual(running_mean(x)[0], np.float32(9) * np.float32(.1))
        self.assertEqual(running_mean(x, direct=True)[0], np.float32(.9))
        self.assertFalse(np.array_equal(running_mean(x), running_mean(x, direct=True)))

    def test_coverage_not_distance(self):
        data = dict(label=np.zeros(2), train_label=np.zeros(11), train_id=np.arange(11),
                    indices=np.arange(5)[:, None], truth=np.stack([np.arange(5), np.ones(5)], 1))
        s = np.tile(np.arange(11.)[:, None], (1, 2))
        old, new = evaluate(s * [1, 0], data), evaluate(s, data)
        all_row, _, _, full = compare("test", "OS", "OO", new, old, np.array([0, 10]))
        self.assertEqual((all_row["common_lists"], all_row["same"], all_row["recovered_lists"]),
                         (1, 1, 1))
        self.assertEqual(full["lds_valid"], 0)
        self.assertIsNone(full["distance"])
        full = list(compare("cross", "OS", "OS", new, new, np.array([10, 0])))[-1]
        self.assertEqual((full["common_lists"], full["common_lds"]), (1, 1))
        for key in ("same", "changed", "replacements", "distance", "lds", "ref_lds", "delta_lds"):
            self.assertIsNone(full[key])
        with self.assertRaises(ValueError):
            alignment(new, old)


if __name__ == "__main__":
    unittest.main()
