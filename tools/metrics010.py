"""固定区块 Pearson 分解与近远配对对比，所有计算使用 float64。"""
import numpy as np
from scipy.special import logsumexp
from capture_dattri import check
from weights007 import describe

EPS = 1e-12
MIN_J = .10
EDGES = (((0, 1), (2, 3)), ((0, 2), (1, 3)))


def residual(x, labels):
    v = x.copy()
    for label in np.unique(labels):
        mask = labels == label
        v[mask] -= x[mask].mean(0)
    return v


def unit(v, tol):
    norms = np.linalg.norm(v, axis=0)
    keep = norms > tol
    return v[:, keep]/norms[keep], keep


def decompose(a, b, width, labels=None):
    n = len(a)
    check(a.ndim == 2 and a.shape == b.shape and n % width == 0 and
          np.isfinite(a).all() and np.isfinite(b).all(), "分解输入")
    valid = (a != a[0]).any(0) & (b != b[0]).any(0)
    x, y = [unit(v-v.mean(0), 0)[0] for v in (a[:, valid].astype(float), b[:, valid].astype(float))]
    design = np.repeat(np.eye(n//width), width, axis=0)
    if labels is not None:
        check(labels.shape == (n,), "类别")
        design = residual(design, labels)
        x, mx = unit(residual(x, labels), EPS)
        y, my = unit(residual(y, labels), EPS)
        x, y = x[:, my[mx]], y[:, mx[my]]
        valid[valid] = mx & my
    basis, s, _ = np.linalg.svd(design, full_matrices=False)
    basis = basis[:, s > EPS*s[0]]
    px, py = [basis @ (basis.T @ v) for v in (x, y)]
    if labels is None:
        for v, proj in ((x, px), (y, py)):
            means = v.reshape(n//width, width, v.shape[1]).mean(1)
            np.testing.assert_allclose(proj, np.repeat(means, width, axis=0), atol=EPS, rtol=0)
    rx, ry = x-px, y-py
    dot = lambda v, w: (v*w).sum(0)
    ax, ay, cb, cw, r = dot(px, px), dot(py, py), dot(px, py), dot(rx, ry), dot(x, y)
    dx, dy = np.linalg.norm(rx, axis=0), np.linalg.norm(ry, axis=0)
    rw = np.divide(cw, dx*dy, out=np.full_like(r, np.nan), where=(dx > EPS) & (dy > EPS))
    error = max(float(np.max(abs(v), initial=0)) for v in
                (r-cb-cw, dot(px, ry), dot(py, rx), ax+dx**2-1, ay+dy**2-1))
    check(error < EPS, "正交或重构")
    mask = np.isfinite(rw)
    return dict(a_x=ax, a_y=ay, c_B=cb, c_W=cw, r=r, r_W=rw, delta=rw-r,
                r_common=r[mask]), valid, dict(rank=basis.shape[1], reconstruction_max=error,
                n=int(valid.sum()), small_x=int((dx <= EPS).sum()), small_y=int((dy <= EPS).sum()),
                common=int(mask.sum()))


def stats(v):
    a = v[np.isfinite(v)]
    return dict(describe(a), positive=int((a > 0).sum()), negative=int((a < 0).sum()),
                zero=int((a == 0).sum()), missing=int(v.size-a.size))


def readouts(logits, label):
    v = np.asarray(logits, float)
    check(v.shape == (299, 10) and np.isfinite(v).all() and label.shape == (299,), "读出")
    true = v[np.arange(299), label]
    odds = true-logsumexp(np.where(label[:, None] == np.arange(10), -np.inf, v), axis=1)
    shifted = v-true[:, None]
    ce = logsumexp(shifted, axis=1)
    err = float(np.max(abs(ce-np.logaddexp(0, -odds))))
    check(np.isfinite(odds).all() and err < EPS, "正交叉熵核对")
    return odds, ce, err


def contrast(y):
    check(y.shape == (2, 4, 299) and np.isfinite(y).all(), "独立重复缺项")
    z = y.astype(float)
    z[1] = y[1, [0, 2, 1, 3]]
    near, far = [((z[:, 0]-z[:, j])**2 + (z[:, 3]-z[:, 3-j])**2).mean(0)/2 for j in (1, 2)]
    den = near+far
    u = np.divide(far-near, den, out=np.zeros_like(den), where=den > 0)
    return near, far, u


def by_identity(y):
    """直接按 a,b,c,d 的身份列边，在 Q 下将两组边的远近对调。"""
    d = []
    for side in range(2):
        edges = [(y[q, i]-y[q, j])**2 for q in (0, 1) for i, j in EDGES[q ^ side]]
        d.append(np.mean(edges, axis=0))
    n, f = d
    return n, f, np.array([(b-a)/(a+b) if a+b else 0. for a, b in zip(n, f)])


def gate(uc, uf):
    uc, uf = np.asarray(uc), np.asarray(uf)
    check(uc.shape == uf.shape == (4,) and np.isfinite([uc, uf]).all(), "缺少完整重复")
    j = uc-uf
    omit = [float(np.delete(j, i).mean()) for i in range(4)]
    count = int(((uc > 0) & (j > 0)).sum())
    passed = dict(positive=bool(uc.mean() > 0), magnitude=bool(j.mean() >= MIN_J),
                  repeats=count >= 3, omissions=min(omit) > 0)
    return dict(U_C=float(uc.mean()), U_F=float(uf.mean()), J=float(j.mean()), J_r=j.tolist(),
                simultaneous=count, omit=omit, passed=passed,
                status="受控实验支持删除后排布影响近远差" if all(passed.values()) else "未通过，停止推进")


def analyze(values, name):
    check(values.shape == (4, 2, 4, 2, 299) and np.isfinite(values).all(), "必须有 64 项")
    parts = np.empty((4, 2, 3, 299))
    err = 0.
    for r in range(4):
        for k in range(2):
            y = values[r, :, :, k].astype(float)
            parts[r, k] = contrast(y)
            alt = np.stack(by_identity(y))
            np.testing.assert_allclose(parts[r, k], alt, atol=EPS, rtol=EPS)
            err = max(err, float(abs(parts[r, k]-alt).max()))
    u = parts[:, :, 2].mean(2)
    j = u[:, 0]-u[:, 1]
    rows = []
    for r in [0, 1, 2, 3, -1]:
        # 汇总分布先在重复间对同一目标取均值，零分母数按目标×重复计。
        block = parts if r == -1 else parts[r:r+1]
        c, f = block.mean(0)
        for k, (n, far, t) in enumerate((c, f, (None, None, c[2]-f[2]))):
            rows.append(dict(readout=name, repeat=r, metric=("C", "F", "J")[k],
                             near=None if k == 2 else float(n.mean()),
                             far=None if k == 2 else float(far.mean()),
                             zero_denom=None if k == 2 else int((block[:, k, :2].sum(1) == 0).sum()),
                             **stats(t)))
    info = dict(U_C=u[:, 0].tolist(), U_F=u[:, 1].tolist(), J_r=j.tolist(),
                omit_J=[float(np.delete(j, i).mean()) for i in range(4)], independent_max=err)
    return rows, info, parts
