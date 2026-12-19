"""011 固定列、线性方差、共同 Pearson 分母和对称预算规则。"""
import numpy as np
from scipy.stats import pearsonr
from capture_dattri import check

EPS = 1e-12
LIMIT = 1.5


def standardize(s):
    s = np.asarray(s, float)
    finite = np.isfinite(s).all(0)
    z = np.where(finite, s, 0.)
    constant = finite & (z == z[0]).all(0)
    z -= z.mean(0)
    norm = np.linalg.norm(z, axis=0)
    small = finite & ~constant & (norm <= EPS)
    good = finite & ~constant & ~small
    return z / np.where(good, norm, 1.), good, dict(
        nonfinite=int(sum(~finite)), constant=int(sum(constant)),
        small_nonconstant=int(sum(small)), valid=int(sum(good)))


def panel(a, b):
    check(a.shape == b.shape and a.ndim == 2, "面板维度")
    x, ma, da = standardize(a)
    y, mb, db = standardize(b)
    t = ma & mb
    same = (x[:, t] == y[:, t]).all(0)
    info = dict(A=da, B=db, valid=int(t.sum()), identical=int(same.sum()),
                neither=int((~ma & ~mb).sum()), excluded=int(sum(~t)))
    check(t.any() and not same.all(), f"无有效对比 {info}")
    return x[:, t], y[:, t], t, info


def protocol(y, a, b):
    y = np.asarray(y, float)
    check(y.ndim == 3 and min(y.shape[:2]) >= 2 and y.shape[2] > 0
          and a.shape == b.shape == y.shape[1:] and np.isfinite(y).all(), "不完整或非有限")
    for x in (a, b):
        np.testing.assert_allclose(x.sum(0), 0, atol=1e-11)
        np.testing.assert_allclose((x*x).sum(0), 1, atol=1e-11, rtol=0)
    terms = (a-b)*y
    g = terms.sum(1)
    centered = y-y.mean(1, keepdims=True)
    np.testing.assert_allclose(g, ((a-b)*centered).sum(1), atol=1e-11, rtol=1e-11)
    v = g.var(0, ddof=1)
    shuffle = terms.var(0, ddof=1).sum(0)
    matrices = np.stack([np.cov(z, rowvar=False) for z in terms.transpose(2, 0, 1)])
    off = 2*np.triu(matrices, k=1).sum((1, 2))
    np.testing.assert_allclose(shuffle, matrices.trace(axis1=1, axis2=2), atol=1e-11, rtol=1e-11)
    np.testing.assert_allclose(v-shuffle, off, atol=1e-11, rtol=1e-11)
    return dict(g=g, v=v, V=float(v.mean()), shuffle=float(shuffle.mean()),
                covariance=float((v-shuffle).mean()), off=float(off.mean()),
                cov_error=float(abs(v-shuffle-off).max()))


def pearson_pair(y, a, b, g):
    # 含两个排布。最后一行专存先平均 Y 的估计，单列分母。
    all_y = np.concatenate([y, y.mean(1, keepdims=True)], axis=1)
    z = all_y-all_y.mean(2, keepdims=True)
    norms = np.linalg.norm(z, axis=2)
    valid = norms > EPS
    mask = valid[:, :-1].all((0, 1))
    mean_mask = mask & valid[:, -1].all(0)
    details = dict(n=int(mask.sum()), excluded=int(sum(~mask)), mean_n=int(mean_mask.sum()),
                   invalid_by_condition=(~valid).sum(2).tolist())
    result = []
    for sl, m in ((slice(None, -1), mask), (slice(-1, None), mean_mask)):
        if not m.any():
            result.append(None)
            continue
        w = z[:, sl][..., m]/norms[:, sl][..., m][:, :, None, :]
        rho = np.stack([(w*x[:, m]).sum(2) for x in (a, b)])
        ref = np.stack([pearsonr(x[:, m][None, None],
                                 all_y[:, sl][..., m], axis=2).statistic for x in (a, b)])
        np.testing.assert_allclose(rho, ref, atol=1e-10, rtol=0)
        projected = g if m is mask else g.mean(1, keepdims=True)
        delta = rho[0]-rho[1]
        err = abs(delta-projected[..., m]/norms[:, sl][..., m])
        check(err.max() < 1e-9, "投影恒等式")
        details["repeat" if m is mask else "mean_first"] = dict(
            pearson_error=float(abs(ref-rho).max()), identity_error=float(err.max()))
        result.append((rho, delta))
    return *result, details


def ratio(c, f):
    return float(c/f) if min(c, f) > 0 and np.isfinite([c, f]).all() else None


def omissions(g):
    n = g.shape[1]
    out = []
    for i in range(n):
        sub = np.delete(g, i, axis=1).var(1, ddof=1)
        # 由中心平方和独立核对同步删一
        alt = ((n-1)*g.var(1, ddof=1)-n/(n-1)*(g[:, i]-g.mean(1))**2)/(n-2)
        np.testing.assert_allclose(sub, alt, atol=1e-11, rtol=1e-11)
        out.append(ratio(*sub.mean(1)))
    return out


def decision(r, omit, var_delta, sd_delta):
    values = [r, *omit]
    if len(omit) != 12 or any(z is None or not np.isfinite(z) or z <= 0 for z in values):
        return "pending", False
    if r >= LIMIT and min(omit) > 1:
        side = 1
    elif r <= 1/LIMIT and max(omit) < 1:
        side = 0
    else:
        return "stop", False
    agree = all(None not in v and v[side] < v[1-side] for v in (var_delta, sd_delta))
    return "CF"[side], bool(agree)


def opposite(a, b):
    a, b = np.sign(a), np.sign(b)
    return dict(n=a.size, opposite=int((a*b < 0).sum()), same=int((a*b > 0).sum()),
                one_tie=int(((a == 0) ^ (b == 0)).sum()), both_tie=int(((a == 0) & (b == 0)).sum()))
