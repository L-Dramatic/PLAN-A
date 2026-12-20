"""019 从作者单次调用提取跨查询统计。此模块不接收参考分数。"""
import math
import sys

import numpy as np

from inputs015 import require

EPS = 1e-12
NOISE = ("lambda", "u", "den_tiny", "den_nonpos", "z_nan", "z_inf")


def finite(x):
    return x is not None and math.isfinite(x)


def value(x):
    return float(x) if finite(x) else None


def bridge(x, f):
    if not finite(x) or not finite(f):
        return None
    h = 2*np.sin(np.pi*np.clip(x, -1., 1.)/6)
    return value(6/np.pi*np.arcsin(np.clip(f*h, -1., 1.)/2))


def factor(theta, rho):
    return (theta/rho, 0) if abs(rho) > EPS else (1., 1)


def finite_bank(u, k):
    return (298*u+3*k)/301 if finite(u) and finite(k) else None


def noise(h, v, r):
    d = v-h/r
    tiny = abs(d) < EPS
    with np.errstate(divide="ignore", invalid="ignore"):
        z = h/np.where(tiny, np.nan, d)
    lam = None if np.isnan(z).all() else value(np.nanmedian(z))
    u = value(np.sqrt(1+lam/r)) if lam is not None and 1+lam/r >= 0 else None
    return {"lambda": lam, "u": u, "den_tiny": int(tiny.sum()), "den_nonpos": int((d <= 0).sum()),
            "z_nan": int(np.isnan(z).sum()), "z_inf": int(np.isinf(z).sum())}


def variants(row):
    n, u, f, scale = [row[k] for k in ("N", "U", "F", "u")]
    return dict(A=bridge(n, f), V=bridge(u, scale), D=bridge(n, scale),
                W=value(scale*n) if finite(scale) and finite(n) else None)


def observe(base, g, ma):
    """仅观察当前线程调用的中间量，不改作者模块。"""
    t = {}
    def capture(frame, event, result):
        if event != "return":
            return
        if frame.f_code is base._estimate.__code__:
            t.update({key: frame.f_locals[key] for key in
                      ("sp_q", "kd_q", "rho_R", "theta", "debiased", "sigma2", "ybar", "factor")})
        elif frame.f_code is base.corrected_pearson.__code__:
            t["q"], t["diag"] = result
    prev = sys.getprofile()
    try:
        sys.setprofile(capture)
        c = base._estimate("corrected", g, ma)
    finally:
        sys.setprofile(prev)
    return t, c


def components(base, g, ma, shared=None, fixed=False, deep=False):
    from corrected_lds.rank_debias import finite_population_unbiased_spearman
    r = len(ma)
    require(r in (5, 20) and ma.shape == (r, 100, 2000) and g.shape == (100, 2000)
            and g.dtype == ma.dtype == np.float64, "shape or dtype")
    t, c = observe(base, g, ma)
    sp, tau, y = t["sp_q"], t["kd_q"], t["ybar"]
    n, k = float(sp.mean()), float(tau.mean())
    u = float(((101*sp-3*tau)/98).mean())
    h = ma.var(0, ddof=1).mean(0)
    v = y.var(0, ddof=1)
    gc, yc = g-g.mean(0), y-y.mean(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.sum(gc*yc, 0)/np.sqrt((gc*gc).sum(0)*(yc*yc).sum(0))
        amplified = np.sqrt(v/np.maximum(v-h/r, v/4))*p
    q = np.clip(amplified, -1., 1.)
    rho, theta = float(p.mean()), float(t["q"].mean())
    f, fallback = factor(theta, rho)
    floor = int((v-h/r < v/4).sum())
    require(floor == int(t["diag"]["floored"].sum()), "floor")
    bad = int((~np.isfinite(amplified)).sum())
    row = dict(N=value(n), K=value(k), U=value(u), rho=value(rho), theta=value(theta),
               F=value(f), C=value(c), fallback=fallback, floor=floor,
               clip=int((abs(amplified) > 1).sum()), invalid_q=bad,
               zero_g=int((np.var(g, axis=0) == 0).sum()), zero_v=int((v == 0).sum()))
    row.update(noise(h, v, r) if shared is None else {key: shared[key] for key in NOISE})
    row.update(variants(row))
    audit = {}
    def close(key, a, b):
        if finite(a) and finite(b):
            audit[key] = float(abs(a-b))
            require(audit[key] <= EPS, key)
        else:
            require(not finite(a) and not finite(b), key)
    close("U", u, (101*n-3*k)/98)
    close("U_author", u, t["debiased"])
    close("rho", rho, t["rho_R"])
    close("theta", theta, t["theta"])
    close("F", f, t["factor"])
    close("C", c, bridge(u, f))
    if not bad:
        close("pearson_q", np.max(abs(q-t["q"])), 0.)
    require(np.array_equal(h, t["sigma2"]), "stacked noise")
    if fixed:
        z = float(finite_population_unbiased_spearman(sp, tau, 100, 300).mean())
        row["Z"] = value(z)
        close("Z", z, finite_bank(u, k))
    if deep:
        from scipy.stats import rankdata
        a, b = rankdata(g.T, axis=1), rankdata(y.T, axis=1)
        a -= a.mean(1, keepdims=True)
        b -= b.mean(1, keepdims=True)
        scores = (a*b).sum(1)/np.sqrt((a*a).sum(1)*(b*b).sum(1))
        right = np.zeros(2000)
        for j in range(1, 100):
            right += np.sign((g[j]-g[:j])*(y[j]-y[:j])).sum(0)
        close("rank", np.max(abs(scores-sp)), 0.)
        close("tau", np.max(abs(right/4950-tau)), 0.)
    return row, audit
