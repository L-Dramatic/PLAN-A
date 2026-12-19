"""固定重复划分。只保留目标汇总，逐目标中间量不写盘。"""
from itertools import combinations
from math import comb
import numpy as np

EPS = 1e-12


def check(ok, message):
    if not ok:
        raise ValueError(message)


def close(x, y, tol=1e-11):
    np.testing.assert_allclose(x, y, atol=tol, rtol=0, equal_nan=False)


def selectors(n, m):
    check(0 < m < n, "预测集大小")
    left = np.asarray(list(combinations(range(n), m)))
    mask = np.zeros((len(left), n), dtype=bool)
    mask[np.arange(len(left))[:, None], left] = True
    return mask


def signs(x):
    return dict(positive=int((x > 0).sum()), negative=int((x < 0).sum()), tie=int((x == 0).sum()))


def compare(a, b):
    x, y = np.sign(a), np.sign(b)
    return dict(same=int((x*y > 0).sum()), opposite=int((x*y < 0).sum()),
                one_tie=int(((x == 0) ^ (y == 0)).sum()), both_tie=int(((x == 0) & (y == 0)).sum()))


def quantiles(x, key):
    return dict(zip([key+"_p10", key+"_median", key+"_p90"], np.quantile(x, [.1, .5, .9]).tolist()))


def prediction_check(y, a, b, mask, pred):
    # 直接先平均 Y 再算两种 Pearson。分批处理所有方向，避免生成大张量。
    m = int(mask[0].sum())
    constants = [0, 0]
    small = mismatch = 0
    halves = []
    for start in range(0, len(mask), 32):
        sub = mask[start:start+32].astype(float)
        avg = (sub @ y.reshape(2, len(mask[0]), -1)/m).reshape(2, len(sub), *a.shape)
        constant = np.ptp(avg, axis=2) == 0
        z = avg-avg.mean(2, keepdims=True)
        norm = np.linalg.norm(z, axis=2)
        valid = (norm > EPS) & ~constant
        u = z/np.where(valid, norm, 1.)[:, :, None, :]
        delta = (u*a).sum(2)-(u*b).sum(2)
        block = pred[:, start:start+len(sub)]
        for i in range(2):
            constants[i] += int(constant[i].sum())
        small += int((~valid & ~constant).sum())
        mismatch += int((valid & (np.sign(delta) != block)).sum())
        block[constant] = 0
        if len(mask[0]) == 2*m:
            halves.append(np.where(valid, delta, np.nan))
    return dict(constant_C=constants[0], constant_F=constants[1], small_norm=small,
                sign_disagreements=mismatch), np.concatenate(halves, 1) if halves else None


def score(g, m, inputs=None):
    g = np.asarray(g, float)
    check(g.ndim == 3 and g.shape[0] == 2 and g.shape[2] and np.isfinite(g).all(), "投影输入")
    n = g.shape[1]
    mask = selectors(n, m)
    pred = np.sign(mask.astype(float) @ g/m)
    val = (~mask).astype(float) @ g/(n-m)
    audit, halves = ({}, None) if inputs is None else prediction_check(*inputs, mask, pred)
    common = val.mean(0)
    u = (pred*common/2).mean((1, 2))
    diff = (pred[1]-pred[0])/2
    single = (diff*val).mean((1, 2))
    bt = (diff*common).mean(0)
    gain = float(u[1]-u[0])
    close([bt.mean(), single.mean()], gain, 1e-12)
    counts = compare(*pred)
    total = pred[0].size
    check(sum(counts.values()) == total, "预测分类")
    row = dict(m=m, validation=n-m, splits=len(mask), targets=g.shape[-1], U_C=float(u[0]),
               U_F=float(u[1]), B=gain, B_score_C=float(single[0]), B_score_F=float(single[1]),
               **counts, **{k+"_rate":v/total for k,v in counts.items()}, **audit)
    return row, bt, (pred[0] != pred[1]).mean(0), halves


def concentration(bt):
    mass = np.sort(np.abs(bt))[::-1]
    total = float(mass.sum())
    out = dict(**signs(bt), **quantiles(bt, "b"), mean=float(bt.mean()))
    for k in (5, 10):
        out[f"top{k}_abs_share"] = float(mass[:k].sum()/total) if total else None
    # 净方向对少数大贡献的敏感度，仅报累计个数，不筛选或重算判据。
    ordered = np.sort(bt*np.sign(bt.mean()))[::-1]
    mass_aligned = np.cumsum(ordered[ordered > 0])
    needed = int(np.searchsorted(mass_aligned, abs(bt.sum())))+1
    out["to_offset_net"] = min(len(mass_aligned), needed) if bt.sum() else 0
    return out


def split_stats(values):
    check(values.shape == (2, 462, 2) and np.isfinite(values).all(), "分半维度")
    a, b = values.transpose(2, 0, 1)
    m, h = (a+b)/2, (a-b)/2
    matrix = (np.abs(h[None]) > np.abs(m[:, None])).sum(2)
    common = (np.abs(h) > np.abs(m.mean(0))).sum(1)
    cc, cf, fc, ff = map(int, matrix.ravel())
    mid = ((cc-fc)+(cf-ff))/2
    gap = ((cc-cf)+(fc-ff))/2
    check(mid+gap == cc-ff, "分半贡献")
    result = dict(N_CC=cc, N_CF=cf, N_FC=fc, N_FF=ff, midpoint=mid, half_gap=gap, reduction=cc-ff)
    for i, side in enumerate("CF"):
        counts = compare(a[i], b[i])
        check(np.array_equal(np.sign(a[i])*np.sign(b[i]) < 0, abs(h[i]) > abs(m[i])), "分半反序")
        result.update({side+"_"+k:v for k,v in counts.items()})
        result[side+"_common"] = int(common[i])
        result[side+"_half_mse"] = float(((a[i]-b[i])**2).mean()/2)
        result.update(quantiles(abs(m[i]), side+"_abs_m"))
        result.update(quantiles(abs(h[i]), side+"_abs_h"))
    return result


def splits(halves, d):
    mask = selectors(12, 6)
    # 词典序第 j 个集合的补集恰在倒序第 j 位。
    check(np.array_equal(~mask, mask[::-1]) and mask[:462, 0].all(), "互补")
    good = np.isfinite(halves).all((0, 1)) & np.isfinite(d).all((0, 1))
    check(good.sum() >= 2, "分半无安全共同列")
    y_first = halves[..., good].mean(2)
    D = d[..., good].mean(2)
    d_first = mask.astype(float) @ D.T/6
    close((d_first+d_first[::-1])/2, np.broadcast_to(D.mean(1), d_first.shape))
    rows = []
    for order, values in (("Y_first", y_first), ("d_first", d_first.T)):
        pairs = np.stack([values[:, :462], values[:, ::-1][:, :462]], axis=2)
        row = split_stats(pairs)
        rows.append(dict(order=order, targets=int(good.sum()), partitions=462, **row))
    return rows


def aggregate_pairs(pairs, size):
    groups = selectors(12, size) if size < 12 else np.ones((1, 12), bool)
    i, j = np.triu_indices(12, 1)
    edges = groups[:, i] & groups[:, j]
    check((edges.sum(1) == comb(size, 2)).all(), "子集边数")
    return groups, (edges.astype(float) @ pairs.reshape(66, 4)/comb(size, 2)).reshape(-1, 2, 2)


def pair_tensor(rows):
    index = {(r["layout"], int(r["r"]), int(r["s"])):r for r in rows}
    check(len(index) == len(rows) == 132, "配对表")
    return np.array([[[float(index[l, i, j][k]) for l in "CF"] for k in ("half_sq_G", "half_sq_d")]
                     for i, j in combinations(range(12), 2)])


def subsets(pairs, raw=None):
    rows, err = [], 0.
    for size in range(2, 13):
        groups, stats = aggregate_pairs(pairs, size)
        result = dict(size=size, subsets=len(groups))
        if raw is not None:
            # 独立从各子集内逐目标重算方差，避免使用全样本中心。
            for k, data in enumerate(raw):
                for start in range(0, len(groups), 32):
                    sel = groups[start:start+32]
                    indices = np.where(sel)[1].reshape(len(sel), size)
                    direct = data[:, indices].var(2, ddof=1).mean(2).T
                    err = max(err, float(abs(direct-stats[start:start+len(sel), k]).max()))
        for metric, (c, f) in zip("VP", stats.transpose(1, 2, 0)):
            check((f > 0).all(), "非正子集分母")
            result.update({metric+"_"+k:v for k,v in signs(c-f).items()})
            for key, arr in (("C", c), ("F", f), ("ratio", c/f)):
                result[metric+"_"+key+"_min"] = float(arr.min())
                result[metric+"_"+key+"_max"] = float(arr.max())
        rows.append(result)
    check(err < 1e-11, "子集复原")
    return rows, err
