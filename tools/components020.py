"""第 020 轮的单次作者调用与逐行预测。没有参考输入。"""
import math

import numpy as np

from components019 import EPS, bridge, factor, finite, observe, value
from inputs015 import require


def beta(m, r, t):
    require(m in (100, 200) and r in (5, 20), "m/r")
    return (0.5*t + 0.75*t*t)/(m-1) + 0.75*t*t/(m*(r-1))


def debias(sp, tau, m):
    return ((m+1)*sp-3*tau)/(m-2)


def candidate(m, r, n, u, f, c, lam):
    require(m in (100, 200) and r in (5, 20), "m/r")
    t = lam/r if finite(lam) and lam >= 0 else None
    bm, b100 = [value(beta(size, r, t)) if t is not None else None for size in (m, 100)]
    def adjust(x):
        return bridge(u, f/(1+x)) if finite(x) and finite(f) and 1+x > EPS else None
    return dict(t=t, beta_m=bm, beta_100=b100, A=bridge(n, f), H=adjust(bm), G=adjust(b100),
                L=value(c*(m-2)/(m-1)) if finite(c) else None,
                D=bridge(n, math.sqrt(1+t)) if t is not None else None)


def noise(h, v, r):
    d = v-h/r
    tiny = abs(d) < EPS
    with np.errstate(divide="ignore", invalid="ignore"):
        z = h/np.where(tiny, np.nan, d)
    lam = None if np.isnan(z).all() else value(np.nanmedian(z))
    return {"lambda": lam, "den_tiny": int(tiny.sum()), "den_nonpos": int((d <= 0).sum()),
            "z_nan": int(np.isnan(z).sum()), "z_inf": int(np.isinf(z).sum())}


def rank_check(g, y):
    from scipy.stats import rankdata
    a, b = rankdata(g.T, axis=1), rankdata(y.T, axis=1)
    a -= a.mean(1, keepdims=True)
    b -= b.mean(1, keepdims=True)
    sp = (a*b).sum(1)/np.sqrt((a*a).sum(1)*(b*b).sum(1))
    m, q = g.shape
    total = np.zeros(q)
    for j in range(1, m):
        total += np.sign((g[j]-g[:j])*(y[j]-y[:j])).sum(0)
    return sp, total/(m*(m-1)//2)


def components(base, g, ma, deep):
    r, m, size = ma.shape
    require(r in (5, 20) and m == 200 and size == 2000 and g.shape == (m, size)
            and g.dtype == ma.dtype == np.float64, "shape or dtype")
    t, c = observe(base, g, ma)
    sp, tau, y = t["sp_q"], t["kd_q"], t["ybar"]
    n, k = float(sp.mean()), float(tau.mean())
    u = float(debias(sp, tau, m).mean())
    h = ma.var(0, ddof=1).mean(0)
    require(np.array_equal(y, ma.mean(0)) and np.array_equal(h, t["sigma2"]), "noise")
    v = y.var(0, ddof=1)
    gc, yc = g-g.mean(0), y-y.mean(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = (gc*yc).sum(0)/np.sqrt((gc*gc).sum(0)*(yc*yc).sum(0))
        amp = np.sqrt(v/np.maximum(v-h/r, v/4))
        raw = p*amp
    q = np.clip(raw, -1., 1.)
    rho, theta = float(p.mean()), float(t["q"].mean())
    avg, cov, loss = float(amp.mean()), float(((amp-amp.mean())*(p-rho)).mean()), float((q-raw).mean())
    f, fallback = factor(theta, rho)
    floor = int((v-h/r < v/4).sum())
    require(floor == int(t["diag"]["floored"].sum()), "floor")
    bad = int((~np.isfinite(raw)).sum())
    row = dict(N=value(n), K=value(k), U=value(u), rho=value(rho), theta=value(theta),
               F=value(f), C=value(c), amp_mean=value(avg), covariance=value(cov),
               clip_loss=value(loss), floor=floor, clip=int((abs(raw)>1).sum()),
               fallback=fallback, invalid_q=bad, zero_g=int((np.var(g, axis=0)==0).sum()),
               zero_v=int((v==0).sum()), **noise(h, v, r))
    row.update(candidate(m, r, n, u, f, c, row["lambda"]))
    missing = [key for key, x in row.items() if x is None]
    if finite(row["lambda"]) and row["lambda"] < 0:
        missing.append("negative_lambda")
    if bad:
        missing.append("invalid_query")
    row.update(valid=int(not missing), reason=",".join(missing))
    audit = {}
    def close(label, x, z):
        if finite(x) and finite(z):
            audit[label] = float(abs(x-z))
            require(audit[label] <= EPS, label)
        else:
            require(not finite(x) and not finite(z), label)
    close("U", u, debias(n, k, m))
    close("U_author", u, t["debiased"])
    close("rho", rho, t["rho_R"])
    close("theta", theta, t["theta"])
    close("theta_identity", theta, avg*rho+cov+loss)
    close("F", f, t["factor"])
    close("C", c, bridge(u, f))
    if not bad:
        close("pearson_q", np.max(abs(q-t["q"])), 0.)
    if deep:
        a, b = rank_check(g, y)
        close("rank", np.max(abs(a-sp)), 0.)
        close("tau", np.max(abs(b-tau)), 0.)
    return dict(values=row, audit=audit)
