"""第 005 轮。按冻结配对分折，迁移 Wang 等的 TRAK 校准规则。"""
from collections import defaultdict

import numpy as np

from capture_dattri import check
from metrics004 import locked_pairs


# 两套网格共享相同的整数量级和 0，只需在每折计算一次细网格。
FINE = np.array([0.] + [10. ** (j / 4) for j in range(-20, 13)])
COARSE_INDEX = np.r_[0, np.arange(1, len(FINE), 4)]
COARSE = FINE[COARSE_INDEX]


def partition(ids, labels, pairs):
    """pairs 为原序列号。每层第一单元给当前目标较少的折，随后严格交替。"""
    ids, labels, pairs = map(np.asarray, (ids, labels, pairs))
    n = len(ids)
    check(ids.shape == labels.shape == (n,) and ids.dtype.kind in "iu"
          and labels.dtype.kind in "iu" and np.unique(ids).size == n, "目标 ID 或标签")
    check(pairs.ndim == 2 and pairs.shape[1] == 2 and pairs.dtype.kind in "iu"
          and (pairs >= 0).all() and (pairs < n).all() and np.unique(pairs).size == pairs.size,
          "配对列号越界或重复")
    check(np.array_equal(labels[pairs[:, 0]], labels[pairs[:, 1]]), "配对必须同标签")
    singles = np.setdiff1d(np.arange(n), pairs.ravel()).reshape(-1, 1)
    strata = defaultdict(list)
    for units in (singles, pairs):
        for unit in units:
            strata[int(labels[unit[0]]), len(unit)].append(unit)
    result = np.empty(n, dtype=np.uint8)
    sizes = [0, 0]
    for key in sorted(strata):
        first = int(sizes[1] < sizes[0])
        for j, unit in enumerate(sorted(strata[key], key=lambda x: ids[x].min())):
            arm = (first + j) % 2
            result[unit] = arm
            sizes[arm] += len(unit)
    return result


def folds(data):
    """旧元数据只作完整性核验。分配不使用真值、分数或历史五法有效性。"""
    return partition(data["target_id"], data["label"], locked_pairs(data)[111])


def indicators(d, u, grid):
    """给定已排除零行的 zV，返回每个目标在每个候选下的 ξ。"""
    d, u, grid = (np.asarray(x, dtype=np.float64) for x in (d, u, grid))
    check(d.ndim == 1 and d.size and (d > 0).all() and u.ndim == 2 and len(u)
          and u.shape[1] == d.size and u.any(1).all() and grid.ndim == 1 and grid.size
          and grid[0] >= 0 and (np.diff(grid) > 0).all()
          and all(np.isfinite(x).all() for x in (d, u, grid)), "校准谱、投影或网格无效")
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        r = 1. / (d[:, None] + grid)
        w = np.square(u) * d
        t1, t2, t3 = (w @ (r ** k) for k in (1, 2, 3))
        xi = t2 / (np.sqrt(t1) * np.sqrt(t3))
    check(np.isfinite(xi).all() and xi.min() >= 0 and xi.max() <= 1 + 1e-9, "ξ 超界")
    return xi


def select(d, u, fold):
    """每折独立选参。选中值只用于另一折，保持评估时的原目标顺序。"""
    d, u, fold = map(np.asarray, (d, u, fold))
    check(d.shape == (2048,) and u.shape == (299, 2048) and d.dtype == u.dtype == np.float64
          and fold.shape == (299,) and fold.dtype == np.uint8
          and np.array_equal(np.unique(fold), [0, 1]), "SI 输入维度、精度或折标不符")
    rows = []
    for f in (0, 1):
        cal = u[fold == f]
        keep = cal.any(axis=1)
        check(keep.any(), f"校准折 {f} 全部为零投影")
        # 仅共同排除真零行，不按 λ 过滤目标；先对各目标的 ξ 取均值。
        means = indicators(d, cal[keep], FINE).mean(axis=0)
        df = (d[:, None] / (d[:, None] + FINE)).sum(axis=0)
        for method, index in (("SI", COARSE_INDEX), ("SI-fine", np.arange(len(FINE)))):
            distance = np.abs(means[index] - .5)
            best = int(np.argmin(distance))  # 网格升序，平手取首个最小值
            for j, c in enumerate(index):
                rows.append(dict(method=method, calibration_fold=f, lambda_value=float(FINE[c]),
                                 mean_xi=float(means[c]), selected=j == best,
                                 distance=float(distance[j]), df=float(df[c]),
                                 boundary=j in (0, len(index) - 1),
                                 n_calibration=int(keep.sum()), excluded_zero=int((~keep).sum())))
    return rows
