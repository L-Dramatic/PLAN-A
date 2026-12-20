"""018 本地数值审计。逐行从不同索引路径检查，复核原函数本次调用的中间量。"""
import math
import sys

import numpy as np

from inputs015 import require


def slices(row, mode, margins, y, g=None, x=None):
    ref = set(row[2:22])
    m, i, cal, order = row[22:122], row[122:127], row[127:142], row[142:]
    if mode == "W500":
        seeds, masks = i, m
    elif mode == "D4500":
        seeds, masks = cal, np.arange(300)
    else:
        seeds = sorted(set(range(40))-ref)
        seen = set(m)
        masks = list(m)+[j for j in order if j not in seen][:150]
    require(not ref.intersection(seeds) and y.shape == (len(seeds), len(masks), 2000), "leak")
    for j, seed in enumerate(seeds):
        require(np.array_equal(y[j], np.take(margins[seed], masks, axis=0)), "readout slice")
    if g is not None:
        require(np.array_equal(x, np.take(g, masks, axis=0)), "prediction slice")


def scale_check(y, lam, u, counts):
    # 跨种子差的平方和复核方差，显式排序核对中位次。只保存误差。
    h = sum((y[i]-y[j])**2 for i in range(5) for j in range(i))/20
    h = h.sum(axis=0)/100
    mean = y.sum(axis=0)/5
    v = ((mean-mean.sum(axis=0)/100)**2).sum(axis=0)/99
    d = v-h/5
    with np.errstate(divide="ignore", invalid="ignore"):
        z = h/np.where(abs(d) < 1e-12, np.nan, d)
    require(counts == [int(np.count_nonzero(a)) for a in
                       (abs(d) < 1e-12, d <= 0, np.isnan(z), np.isinf(z))], "noise counts")
    valid = np.sort(z[~np.isnan(z)])
    if not len(valid):
        require(not math.isfinite(lam) and not math.isfinite(u), "undefined")
        return None
    mid = (valid[(len(valid)-1)//2]+valid[len(valid)//2])/2
    require(np.isclose(mid, lam, atol=1e-10, rtol=0, equal_nan=True), "lambda")
    if not math.isfinite(lam) or lam < -5:
        require(not math.isfinite(u), "scale validity")
        return None
    residual = max(abs(mid-lam), abs(u*u-1-mid/5))
    require(residual < 1e-10, "scale")
    return float(residual)


def corrected_once(estimate, g, ma, deep):
    # 只观察当前线程作者调用的返回帧。既不修改作者模块，也不再调用估计器。
    observed = {}
    def trace(frame, event, arg):
        if event == "return" and frame.f_code is estimate.__code__:
            observed.update({k: frame.f_locals[k] for k in
                             ("ybar", "sigma2", "theta", "rho_R", "sp_q", "kd_q", "debiased")})
    prior = sys.getprofile()
    try:
        sys.setprofile(trace)
        value = estimate("corrected", g, ma)
    finally:
        sys.setprofile(prior)
    if not math.isfinite(value):
        return None, None
    m, r = len(g), len(ma)
    t = observed
    y = t["ybar"]
    gc, yc = g-g.mean(0), y-y.mean(0)
    dot = np.einsum("ij,ij->j", gc, yc)
    gx = np.linalg.norm(gc, axis=0)
    sy = np.sum(yc*yc, axis=0)
    denom = np.maximum(sy-(m-1)*t["sigma2"]/r, sy/4)
    theta = np.clip(dot/(gx*np.sqrt(denom)), -1, 1).mean()
    rho = (dot/(gx*np.sqrt(sy))).mean()
    u = ((m+1)*t["sp_q"].mean()-3*t["kd_q"].mean())/(m-2)
    factor = theta/rho if abs(rho) > 1e-12 else 1.
    bridge = factor*2*math.sin(math.pi*np.clip(u, -1, 1)/6)
    errors = [abs(theta-t["theta"]), abs(rho-t["rho_R"]), abs(u-t["debiased"]),
              abs(math.sin(value*math.pi/6)*2-np.clip(bridge, -1, 1))]
    if deep:
        from scipy.stats import rankdata
        avg = sum(ma)/r
        sig = sum(np.square(z-avg) for z in ma).sum(0)/(m*(r-1))
        require(np.allclose(sig, t["sigma2"], atol=1e-12, rtol=1e-12), "stacked variance")
        require(np.array_equal(avg, y), "mean")
        a, b = rankdata(g.T, axis=1), rankdata(avg.T, axis=1)
        a -= a.mean(1, keepdims=True)
        b -= b.mean(1, keepdims=True)
        sp = (a*b).sum(1)/np.sqrt((a*a).sum(1)*(b*b).sum(1))
        # 按右端点遍历全部无序对，含并列时贡献 0。
        tau = np.zeros(g.shape[1])
        for j in range(1, m):
            tau += np.sign((g[j]-g[:j])*(avg[j]-avg[:j])).sum(0)
        errors.extend([np.max(abs(sp-t["sp_q"])), np.max(abs(tau*2/(m*(m-1))-t["kd_q"]))])
    require(np.isfinite(errors).all() and max(errors) < 1e-10, "corrected components")
    return float(value), float(max(errors))
