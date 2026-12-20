"""重复内积与信号估计。只依赖 NumPy，不读取历史模型。"""
import numpy as np

KEYS = ("Q_CC", "Q_FF", "Q_CF", "Q_WW", "V_C", "V_F", "V_W")
PAIRS = ((0, 0), (1, 1), (0, 1), (2, 2))
FIELDS = ("K_CC", "K_FF", "K_CF")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def error(a, b):
    diff = float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
    check(diff <= 1e-10, f"数值核验 {diff}")
    return diff


def stacked(x):
    x = np.asarray(x, dtype=np.float64)
    check(x.ndim == 4 and x.shape[0] == 2 and x.shape[1] >= 2 and min(x.shape[2:]) > 0
          and np.isfinite(x).all(), "输入应为有限的 [2,n,T,k]")
    return np.concatenate([x, x.mean(0, keepdims=True)], axis=0)


def kernel(x):
    """每对先沿向量维求和，再沿目标取均值，保留交叉项方向。"""
    y = stacked(x)
    def dot(a, b):
        return np.array([[np.mean((r*s).sum(-1)) for s in b] for r in a])
    cc, ff, cf, ww = [dot(y[i], y[j]) for i,j in PAIRS]
    error(dot(y[1], y[0]), cf.T)
    error((cc+ff+cf+cf.T)/4, ww)
    return np.stack([cc, ff, cf])


def from_kernel(k):
    """只用三个公开内积矩阵重建。对角线只参与方差和均值平方的核验。"""
    k = np.asarray(k, dtype=float)
    check(k.ndim == 3 and k.shape[0] == 3 and k.shape[1] == k.shape[2] >= 2
          and np.isfinite(k).all(), "内积缺失或形状不符")
    cc, ff, cf = k
    error(cc, cc.T)
    error(ff, ff.T)
    ww = (cc+ff+cf+cf.T)/4
    n = len(cc)
    off = ~np.eye(n, dtype=bool)
    q = [float(mat[off].mean()) for mat in (cc, ff, cf, ww)]
    error(q[3], (q[0]+q[1]+2*q[2])/4)
    i, j = np.triu_indices(n, 1)
    v = []
    for mat, val in zip((cc, ff, ww), (q[0], q[1], q[3])):
        distances = (mat[i, i]+mat[j, j]-2*mat[i, j])/2
        check(distances.min() >= -1e-10, "负平方距离")
        v.append(float(distances.mean()))
        error(mat.mean()-v[-1]/n, val)
    paired_cov = (np.trace(cf)-n*cf.mean())/(n-1)
    error(cf.mean()-paired_cov/n, q[2])
    return dict(zip(KEYS, q+v), noise6_C=v[0]/6, noise6_F=v[1]/6)


def corrected(x):
    """均值内积扣除同一重复的样本协方差。"""
    y = stacked(x)
    n, targets = y.shape[1:3]
    mu = y.mean(1)
    centered = y-mu[:, None]
    cov = np.einsum("artk,brtk->ab", centered, centered)/((n-1)*targets)
    q = np.einsum("atk,btk->ab", mu, mu)/targets-cov/n
    return np.array([q[i,j] for i,j in PAIRS]+list(cov.diagonal()))


def total_formula(x):
    """按目标用总和乘积减去配对项，然后再平均。"""
    y = stacked(x)
    n = y.shape[1]
    def cross(a, b):
        return ((a.sum(0)*b.sum(0)-(a*b).sum(0)).sum(-1)/(n*(n-1))).mean()
    return np.array([cross(y[i], y[j]) for i,j in PAIRS] +
                    [z.var(0, ddof=1).sum(-1).mean() for z in y])


def inner_rows(panel, name, k, targets):
    return [dict(panel=panel, X=name, r=r, s=s, targets=targets,
                 **dict(zip(FIELDS, k[:, r, s].tolist()))) for r,s in np.ndindex(k.shape[1:])]


def recover(rows, n=12, targets=297):
    check(len(rows) == n*n, "记录不完整")
    k = np.full((3, n, n), np.nan)
    for row in rows:
        i, j = int(row["r"]), int(row["s"])
        check(0 <= i < n and 0 <= j < n and int(row["targets"]) == targets
              and np.isnan(k[:, i, j]).all(), "重复对或分母错误")
        k[:, i, j] = [float(row[name]) for name in FIELDS]
    check(np.isfinite(k).all(), "内积非有限或缺项")
    return k


def estimates(panel, name, k, targets, raw=None):
    n = k.shape[1]
    rows, deviations = [], []
    for omitted in [None, *range(n)]:
        mask = np.arange(n) != omitted if omitted is not None else np.ones(n, bool)
        size = int(mask.sum())
        values = from_kernel(k[:, mask][:, :, mask])
        if raw is not None:
            direct = [values[key] for key in KEYS]
            a, b = corrected(raw[:, mask]), total_formula(raw[:, mask])
            deviations.append([error(direct, a), error(direct, b), error(a, b)])
        row = dict(panel=panel, X=name, n=size, targets=targets, ordered_pairs=size*(size-1), **values)
        if omitted is not None:
            row["omit"] = omitted
        rows.append(row)
    main, leave = rows[0], rows[1:]
    for key in [*KEYS, "noise6_C", "noise6_F"]:
        vals = np.array([r[key] for r in leave])
        for field, v in zip(("min", "max", "positive", "negative", "tie"),
                            (float(vals.min()), float(vals.max()), int(sum(vals > 0)),
                             int(sum(vals < 0)), int(sum(vals == 0)))):
            main[f"omit_{key}_{field}"] = v
    return main, leave, (np.max(deviations, axis=0).tolist() if deviations else None)
