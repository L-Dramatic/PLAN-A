"""只读主读出。跨删除身份、跨目标和分半是三个不同的比较。"""
from itertools import combinations, product
import numpy as np

from capture_dattri import check
from metrics011 import EPS, opposite, ratio
from summarize011 import signs


def close(x, y):
    np.testing.assert_allclose(x, y, atol=1e-10, rtol=1e-10)


def class_orders(labels):
    pairs = [np.flatnonzero(labels == c) for c in np.unique(labels)]
    check(all(len(pair) == 2 for pair in pairs), "类内配对")
    for bits in product(range(2), repeat=len(pairs)):
        p = np.arange(len(labels))
        for bit, pair in zip(bits, pairs):
            if bit:
                p[pair] = pair[::-1]
        yield p


def references(w, v):
    check(w.ndim == 3 and v.shape == w.shape[1:] and min(w.shape[:2]) >= 2 and w.shape[2]
          and np.isfinite(w).all() and np.isfinite(v).all(), "参照维度或缺失")
    close(v.sum(0), 0)
    k = len(v)
    centered = w-w.mean(1, keepdims=True)
    g = (v*centered).sum(1)
    close(g, (v*w).sum(1))
    obs = g.var(0, ddof=1)
    length = (v*v).sum(0)
    ref = length*centered.var(0, ddof=1).sum(0)/(k-1)
    i, j = np.triu_indices(k, 1)
    dif = (w[:, i]-w[:, j]).var(0, ddof=1)
    check_obs = -(v[i]*v[j]*dif).sum(0)
    check_ref = length*dif.mean(0)/2
    close(obs, check_obs)
    close(ref, check_ref)
    return float(obs.mean()), float(ref.mean()), float(max(abs(obs-check_obs).max(), abs(ref-check_ref).max()))


def exchange(w, v, labels):
    # A、B 同步换行等价于直接交换 v。每个二进制方案在所有轴上共用。
    orders = np.array(list(class_orders(labels)))
    values = []
    for block in np.array_split(orders, max(1, len(orders)//32)):
        dots = np.einsum("lrkt,bkt->blrt", w, v[block])
        values.append(dots.var(2, ddof=1).mean(2))
    return np.concatenate(values)


def score_row(scope, w, v, labels):
    obs, ref, error = np.array([references(z, v) for z in w]).T
    swapped = exchange(w, v, labels)
    close(swapped[0], obs)
    valid = np.isfinite(swapped).all(1) & (swapped[:, 1] > 0)
    ratios = swapped[valid, 0]/swapped[valid, 1]
    q = np.quantile(ratios, [.1, .5, .9]).tolist() if ratios.size else [None]*3
    row = dict(scope=scope, n=v.shape[1], configurations=len(swapped), valid_ratios=len(ratios),
               ratio_p10=q[0], ratio_median=q[1], ratio_p90=q[2], pair_max_error=float(error.max()))
    for name, values in (("obs", obs), ("ref", ref), ("class", swapped.mean(0))):
        row[name+"_C"], row[name+"_F"] = map(float, values)
        row["R_"+name] = ratio(*values)
    row["obs_over_ref"] = row["R_obs"]/row["R_ref"] if row["R_obs"] and row["R_ref"] else None
    return row


def target_covariance(d):
    n = d.shape[-1]
    def one(x):
        matrix = np.atleast_2d(np.cov(x, rowvar=False, ddof=1))
        diag = x.var(0, ddof=1).mean()/n
        cross = 2*np.triu(matrix, k=1).sum()/n**2
        total = x.mean(1).var(ddof=1)
        close(total, diag+cross)
        return dict(S2=float(total), P_over_n=float(diag), off=float(cross))
    c, f = map(one, d)
    gap = {k:c[k]-f[k] for k in c}
    share = {k:gap[k]/gap["S2"] if abs(gap["S2"]) > 1e-15 else None for k in ("P_over_n", "off")}
    return dict(n=n, C=c, F=f, gap=gap, share=share)


def leave_one(d):
    means = d.mean(2)
    out = []
    for r in range(12):
        x = np.delete(means, r, axis=1)
        item = dict(omit_S_ratio=ratio(*x.std(1, ddof=1)))
        for side, y in zip("CF", x):
            item[side] = dict(omit_D=float(y.mean()), winner="A" if y.mean() > 0 else
                              "B" if y.mean() < 0 else "tie", **signs(y))
        out.append(item)
    return out


def halves():
    return [(left, tuple(sorted(set(range(12))-set(left))))
            for left in combinations(range(12), 6) if left[0] == 0]


def half_stats(values, n):
    # 每个分半的两侧分数形状为 [排布, 划分, 半组]。
    out = dict(targets=n)
    for side, a in zip("CF", values):
        out[side] = dict(**opposite(a[:, 0], a[:, 1]),
                         half_mse=float(((a[:, 0]-a[:, 1])**2).mean()/2))
    return out


def d_first(d, groups):
    scores = d.mean(2)
    out = half_stats(scores[:, groups].mean(-1), d.shape[-1])
    for side, x in zip("CF", scores):
        np.testing.assert_allclose(out[side]["half_mse"], x.var(ddof=1)/6, atol=1e-15, rtol=1e-11)
    return out


def split(y, v, d):
    groups = np.array(halves())
    check(groups.shape == (462, 2, 6), "互补半组")
    # 不按划分选择列。先累积所有半组的有效列，再在固定交集上求均值。
    good = np.ones(v.shape[1], bool)
    scores = []
    for pair in groups:
        avg = y[:, pair].mean(2)
        centered = avg-avg.mean(2, keepdims=True)
        norm = np.linalg.norm(centered, axis=2)
        good &= (norm > EPS).all((0, 1))
        scores.append((centered*v).sum(2)/np.where(norm > EPS, norm, 1.))
    out = dict(original=len(good), common=int(good.sum()), d_first_original=d_first(d, groups))
    if good.any():
        out.update(y_first=half_stats(np.stack(scores, axis=1)[..., good].mean(-1), int(good.sum())),
                   d_first=d_first(d[..., good], groups))
    else:
        out.update(y_first=None, d_first=None)
    return out


def diagnose(y, a, b, labels):
    check(y.shape == (2, 12, len(labels), a.shape[1]) and a.shape == b.shape == y.shape[2:]
          and np.isfinite(y).all(), "配对不完整")
    v = a-b
    z = y-y.mean(2, keepdims=True)
    close((y*v).sum(2), (z*v).sum(2))
    norm = np.linalg.norm(z, axis=2)
    valid = (norm > EPS).all((0, 1))
    rows = [score_row("z_all", z, v, labels)]
    shifted = (z*v).var(1, ddof=1).sum(1).mean(1)
    extra = dict(shifted_shuffle=shifted.tolist(),
                 shifted_covariance=[rows[0]["obs_"+s]-float(h) for s,h in zip("CF", shifted)],
                 pearson_n=int(valid.sum()))
    if not valid.any():
        return rows, extra
    u = z[..., valid]/norm[..., valid][:, :, None, :]
    rows.append(dict(rows[0], scope="z_common") if valid.all()
                else score_row("z_common", z[..., valid], v[:, valid], labels))
    rows.append(score_row("u_common", u, v[:, valid], labels))
    d = (a[:, valid]*u).sum(2)-(b[:, valid]*u).sum(2)
    close(d, (y[..., valid]*v[:, valid]).sum(2)/norm[..., valid])
    extra.update(target_cov=target_covariance(d), leave=leave_one(d),
                 halves=split(y[..., valid], v[:, valid], d))
    return rows, extra
