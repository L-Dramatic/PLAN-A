"""第 006 轮历史频数检查。全部测试均使用合成名单或公开计数。"""
from itertools import product
import unittest

import numpy as np

from history006 import SEEDS, frequency, public_bound


def sample():
    # 三个同类目标，共用相同的 20 张训练图；另有 2 张同类图从未入选，3 张异类图。
    data = dict(train_id=np.arange(25), train_label=np.r_[np.zeros(22), np.ones(3)],
                target_id=np.array([2, 101, 53]), label=np.zeros(3), explore=np.ones(3, bool))
    base = {g: {} for g in "AB"}
    for g, seed in product("AB", SEEDS):
        ids = np.tile(np.arange(10), (3, 1))
        if g == "B":
            ids += 10
        if seed % 2:
            ids = ids[:, ::-1]
        base[g][seed] = dict(valid=np.ones(3, bool), lists=ids)
    return base, data


class History006Tests(unittest.TestCase):
    def test_complete_grid_dedup_and_bound(self):
        rows, stats, per_target = frequency(*sample())
        cells = {(x["a"], x["b"]): x["count"] for x in rows}
        self.assertEqual(len(cells), 25)
        self.assertEqual({k: v for k, v in cells.items() if v}, {(0, 0): 6, (4, 0): 30, (0, 4): 30})
        self.assertEqual(stats["candidates"], 66)
        self.assertEqual(stats["ge3"], 60)
        self.assertEqual(stats["affected"], 3)
        self.assertEqual(stats["unique_train"], 20)
        self.assertEqual(stats["top10_count"], 30)
        self.assertEqual(stats["top10_share"], .5)
        self.assertEqual(stats["bound"]["lower_bound"], 60)
        np.testing.assert_array_equal(per_target, [20, 20, 20])

    def test_directions_and_common_masks(self):
        base, data = sample()
        base["B"][101]["lists"][0] = np.arange(10)
        base["A"][102]["lists"][1] += 10
        base["B"][103]["valid"][2] = False
        _, stats, per_target = frequency(base, data)
        self.assertEqual(stats["directions"], {"0_3": 10, "0_4": 0, "1_4": 10,
                                               "3_0": 10, "4_0": 0, "4_1": 10})
        self.assertEqual(stats["targets"], 2)
        self.assertEqual(stats["candidates"], 44)
        np.testing.assert_array_equal(per_target, [20, 20, -1])

    def test_holdout_and_bad_train_id(self):
        base, data = sample()
        data["explore"][1] = False
        with self.assertRaises(ValueError):
            frequency(base, data)
        for value in (-1, 1, 24, 25):
            base, data = sample()
            base["A"][102]["lists"][0, 0] = value
            with self.assertRaises(ValueError):
                frequency(base, data)

    def test_public_integer_reconstruction(self):
        row = dict(n_lists=299, within_pairs_each=6, different_pairs=12, same_pairs=4,
                   within_A=10-15600/(6*299), within_B=10-15525/(6*299),
                   cross_same=10-7600/(4*299), cross_different=10-22823/(12*299))
        bound = public_bound(row)
        self.assertEqual((bound["numerator"], bound["lower_bound"]), (7907, 989))
        row["within_A"] = 1.304
        with self.assertRaises(ValueError):
            public_bound(row)


if __name__ == "__main__":
    unittest.main()
