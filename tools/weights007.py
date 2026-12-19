"""第 007 轮。组内条件均值、全训练集分解和同组整行置换。"""
import numpy as np

from capture_dattri import check
from metrics004 import SEEDS
from replay006 import crossed
from swap006 import distances, validate


def describe(x):
    x = np.asarray(x, float).ravel()
    check(np.isfinite(x).all(), "分布有非有限值")
    fields = ("min", "p10", "median", "p90", "max")
    values = np.quantile(x, [0, .1, .5, .9, 1]).tolist() if x.size else [None]*5
    return dict(n=x.size, mean=float(x.mean()) if x.size else None, **dict(zip(fields, values)))


def controls(q, h, base, *, collect=False):
    q = np.asarray(q, np.float64)
    check(q.ndim == 2 and q.size and h.shape == q.shape and h.dtype == bool
          and base.shape == (q.shape[1],) and base.dtype == np.float32 and all(
              np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1 for x in (q, base)), "输入或范围")
    n, m = h.sum(0), len(q)
    ok = (n > 0) & (n < m)
    u = np.full(len(n), np.nan)
    v = u.copy()
    u[n > 0] = (q*h).sum(0)[n > 0] / n[n > 0]
    v[n < m] = (q*~h).sum(0)[n < m] / (m-n[n < m])
    mean, p = q.mean(0), n[ok]/m
    mix = (u[ok]+v[ok])*.5
    first = mean[ok] - (p*u[ok]+(1-p)*v[ok])
    second = mean[ok]-mix - (p-.5)*(u[ok]-v[ok])
    err = [float(np.max(abs(x), initial=0)) for x in (first, second)]
    check(max(err) <= 1e-13, "条件均值恒等式失败")
    bal, out = base.copy(), base.copy()
    bal[ok], out[ok] = mix, v[ok]
    bal[2*n == m] = base[2*n == m]
    if not collect:
        return bal, out
    rows = []
    for i in range(m+1):
        mask = n == i
        row = dict(seen=i, images=int(mask.sum()), fallback=i in (0, m))
        for name, x in (("u", u), ("v", v), ("u_minus_v", u-v),
                        ("balanced_minus_original", bal.astype(float)-base),
                        ("out_minus_original", out.astype(float)-base)):
            selected = x[mask & np.isfinite(x)]
            row.update({name+"_"+k: value for k, value in describe(selected).items()})
        rows.append(row)
    detail = dict(both=int(ok.sum()), identity_max=err, abs_mean_error=describe(abs(mean-base)),
                  abs_balanced_minus_half_out=describe(abs(bal.astype(float)-.5*out)),
                  exact_half_out=int((bal == .5*out).sum()), zero_u=int((u == 0).sum()))
    return bal, out, rows, detail


def pooled(q, h):
    """仅描述，先跨训练图求和。固定均分下的分组均值差平方有相同系数。"""
    check(h.shape == q.shape and h.dtype == bool and len(q) % 2 == 0, "分解输入")
    x = q.astype(float)-q.mean(0, dtype=float)
    z = h-h.mean(0)
    ss, hh = (x*x).sum(0), (z*z).sum(0)
    fit = np.divide((x*z).sum(0)**2, hh, out=np.zeros_like(ss), where=hh > 0)
    scale = 4/(len(q)*(len(q)-1))
    return dict(total=float(ss.sum()), fitted=float(fit.sum()),
                ratio=float(fit.sum()/ss.sum()) if ss.sum() else None,
                constant_H=int((hh == 0).sum()), coefficient=scale,
                mean_split_mse=float(ss.mean()*scale), mean_fitted_mse=float(fit.mean()*scale),
                noise_ratio=float(ss[hh > 0].sum()/ss.sum()/(len(q)-1)) if ss.sum() else None)


def q_distance(w):
    a, b = (w[g].astype(float) for g in "AB")
    return dict(mse=float(np.mean((a-b)**2)), rmse=float(np.sqrt(np.mean((a-b)**2))),
                unit_distance=float(np.linalg.norm(a/np.linalg.norm(a)-b/np.linalg.norm(b))))


def permute(h, order):
    check(np.array_equal(np.sort(order), np.arange(len(h))), "非置换")
    return h[order]


def placebo(kernels, h, q, original, permutations, data):
    """不接收真值或模型分数，仅从四格计算 DQ、T。"""
    meta = {k: data[k] for k in ("train_id", "train_label", "label")}
    rows = []
    for i, orders in enumerate(permutations):
        w = {g: controls(q[g], permute(h[g], order), original[g])[0]
             for g, order in zip("AB", orders)}
        cells = crossed(kernels, w, meta)
        valid, _ = validate(cells)
        check(valid.all(), f"置换 {i} 名单缺失")
        d = distances(cells, valid)
        rows.append(dict(draw=i+1, fixed_A=int((orders[0] == np.arange(10)).sum()),
                         fixed_B=int((orders[1] == np.arange(10)).sum()), targets=int(valid.sum()),
                         seeds=len(SEEDS), DQ=float(d["DQ"].mean()), T=float(d["T"].mean())))
    return rows
