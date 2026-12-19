"""第 009 轮。逐列 Pearson 与按连续区块、训练标签条件化的距离。"""
import numpy as np
from scipy.stats import rankdata

from capture_dattri import check
from weights007 import describe

WIDTH = 250
LAGS = (1, 2, 4, 8, 16, 32, 64, 128)
THRESHOLD = .10


def permutation(ids, n):
    v = np.asarray(ids)
    check(v.shape == (n,) and v.dtype.kind in "iuf" and np.isfinite(v).all()
          and np.array_equal(np.sort(v), np.arange(n)), "删除 ID 必须精确覆盖整数范围")
    ids = v.astype(np.int64)
    back = np.argsort(ids)
    check(np.array_equal(back[ids], np.arange(n)) and
          np.array_equal(ids[back], np.arange(n)), "删除 ID 逆置换")
    return back


def restrict(tensor, ids, shape=(5000, 500), count=299):
    import torch
    check(tuple(tensor.shape) == shape and ids.shape == (count,) and ids.dtype.kind in "iu"
          and (ids[1:] > ids[:-1]).all() and ids.min() >= 0 and ids.max() < shape[1], "探索绑定")
    return torch.index_select(tensor, 1, torch.as_tensor(ids, dtype=torch.long))


def valid(a):
    finite = np.isfinite(a).all(0)
    return finite & (a != a[:1]).any(0)


def pearson(x, y):
    check(x.shape == y.shape and x.ndim == 2, "评分对齐")
    use = valid(x) & valid(y)
    a, b = (np.asarray(v[:, use], float) for v in (x, y))
    a, b = a-a.mean(0), b-b.mean(0)
    r = np.full(len(use), np.nan)
    r[use] = (a*b).sum(0)/(np.linalg.norm(a, axis=0)*np.linalg.norm(b, axis=0))
    return r


def diagnostics(x):
    finite = np.isfinite(x).all(0)
    d = x[:, finite]
    eq = np.diff(np.sort(d, axis=0), axis=0) == 0
    tied = np.vstack([eq, np.zeros((1, d.shape[1]), bool)])
    tied[1:] |= eq
    adjacent = d[1:] == d[:-1]
    within = np.arange(1, len(d)) % WIDTH != 0
    return dict(nonfinite=int((~finite).sum()), constant=int((finite & ~valid(x)).sum()),
                valid=int(valid(x).sum()), tied_columns=int(eq.any(0).sum()),
                duplicate_fraction=describe(eq.sum(0)/len(d)), tied_fraction=describe(tied.mean(0)),
                adjacent_equal=describe(adjacent.mean(0)), within_equal=describe(adjacent[within].mean(0)),
                identical_rows=int(adjacent.all(1).sum()) if finite.all() else None,
                equal_within_rows=int(adjacent[within].all(1).sum()) if finite.all() else None)


def standard(a, rank=True):
    check(a.ndim == 2 and valid(a).all(), "有限且非恒定列")
    v = np.asarray(a, float)
    if rank:
        v = rankdata(v, axis=0, method="average")
    return (v-v.mean(0))/v.std(0, ddof=1)


def distances(x, labels, h=1, width=WIDTH):
    x, labels = np.asarray(x, float), np.asarray(labels)
    check(x.ndim == 2 and x.size and np.isfinite(x).all() and labels.shape == (len(x),)
          and labels.dtype.kind in "iu" and isinstance(width, int) and isinstance(h, int)
          and 0 < h < width and len(x) % width == 0, "区块、标签或间距")
    obs, ref, same = [], [], 0
    for start in range(0, len(x), width):
        a = x[start:start+width]
        _, k, n = np.unique(labels[start:start+width], return_inverse=True, return_counts=True)
        groups = [a[k == j] for j in range(len(n))]
        mu = np.stack([v.mean(0) for v in groups])
        var = np.stack([v.var(0) for v in groups])
        left, right = k[:-h], k[h:]
        expected = var[left]+var[right]+(mu[left]-mu[right])**2
        mask = left == right
        count = n[left[mask], None]
        expected[mask] = 2*var[left[mask]]*count/(count-1)
        same += int(mask.sum())
        obs.append(((a[h:]-a[:-h])**2).mean(0))
        ref.append(expected.mean(0))
    return np.stack(obs), np.stack(ref), same


def independent(x, labels, h, width=WIDTH):
    """独立交叉核验。计算所有行对欧氏距离，再按实际端点标签对查表。"""
    obs, ref = [], []
    from scipy.spatial.distance import cdist
    for start in range(0, len(x), width):
        block = x[start:start+width]
        group = labels[start:start+width]
        dist = cdist(block, block, metric="sqeuclidean")/block.shape[1]
        np.fill_diagonal(dist, np.nan)
        obs.append(dist.diagonal(h).mean())
        keys = list(zip(group[:-h], group[h:]))
        means = {key: np.nanmean(dist[np.ix_(group == key[0], group == key[1])])
                 for key in set(keys)}
        ref.append(np.mean([means[key] for key in keys]))
    return np.array([obs, ref])


def reduction(d, e):
    return float(1-d/e) if e > 0 else None


def measure(name, x, labels, h=1):
    d, e, same = distances(x, labels, h)
    blocks = np.array([d.mean(1), e.mean(1)])
    other = independent(x, labels, h)
    err = float(abs(other-blocks).max())
    check(err < 1e-11, "独立 D/E 不符")
    total = len(d)*(WIDTH-h)
    good = e.mean(0) > 0
    a = 1-d[:, good].mean(0)/e[:, good].mean(0)
    omitted = [reduction(*np.delete(blocks, i, axis=1).mean(1)) for i in range(len(d))]
    defined = [v for v in omitted if v is not None]
    row = dict(source=name, h=h, columns=x.shape[1], edges=total, same_label=same,
               same_rate=same/total, D=float(d.mean()), E=float(e.mean()), A=reduction(d.mean(), e.mean()),
               n_A=len(a), median_A=float(np.median(a)) if len(a) else None,
               positive=int((a > 0).sum()), negative=int((a < 0).sum()), zero=int((a == 0).sum()),
               omissions=len(defined), omit_min=min(defined, default=None), omit_max=max(defined, default=None),
               nonpositive=sum(v <= 0 for v in defined), max_check_error=err)
    return row, dict(column_A=describe(a), omit_A=omitted), (d, e)


def decide(rows, nonfinite=False):
    by = {r["source"]: r for r in rows if r["h"] == 1}
    needed = {"loo_rank", "pixels", "score_rank", "loo_shared", "score_shared"}
    if nonfinite or not needed.issubset(by) or any(by[k]["A"] is None for k in needed):
        return dict(status="待定")
    m = by["loo_rank"]
    if m["omissions"] != 20 or not m["n_A"]:
        return dict(status="待定")
    tests = dict(effect=m["A"] >= THRESHOLD, median=m["median_A"] > 0,
                 omissions=m["nonpositive"] == 0, pixels=m["A"] > by["pixels"]["A"],
                 score=by["loo_shared"]["A"] > by["score_shared"]["A"])
    return dict(status="保留编号结构线索" if all(tests.values()) else "停止该线索", passed=tests)
