"""024 整面板独立适配与逐查询复核。"""
import numpy as np

from components020 import (EPS, bridge, debias, factor, finite, noise,
                           observe, rank_check, require, value)


def full_components(base, g, ma, deep):
    r, m, size = ma.shape
    require(r in (5, 20) and m == 400 and size == 2000 and g.shape == (m, size)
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
    lam = row["lambda"]
    ratio = lam/r if finite(lam) and lam>=0 else None
    beta = None if ratio is None else (.5*ratio+.75*ratio**2)/(m-1)+.75*ratio**2/(m*(r-1))
    row.update(t=ratio,beta_m=beta,A=bridge(n,f),
               H=bridge(u,f/(1+beta)) if finite(f) and finite(beta) else None)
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
    close("U", u, ((m+1)*n-3*k)/(m-2))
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
