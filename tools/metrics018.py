"""018 冻结的统计与判断。先配对，后按流汇总。"""
import itertools
import math

import numpy as np

EPS = 1e-12
METHODS = ("S", "E", "T")


def arguments():
    for x in METHODS:
        for k in ("N", "C", "W500"):
            yield x, k, "C"
    for x, y in itertools.combinations(METHODS, 2):
        for k in ("N", "C", "W500"):
            yield x+"-"+y, k, "C"
    for k in ("Q5000", "W5000"):
        yield "S", k, "C"
        for d in ("D5000", "D4500"):
            yield "S", d, k


def decision(n, delta):
    if n != 200 or delta is None or not math.isfinite(delta):
        return "incomplete"
    return "retain" if delta < 0 else "stop"


def joint(states):
    if len(states) != 2 or "incomplete" in states:
        return "incomplete"
    return "retain" if states == ["retain", "retain"] else "stop"


def rms(x):
    return float(np.sqrt(np.mean(x*x))) if len(x) else None


def compare(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    a, b = x[ok], y[ok]
    n = len(a)
    r, t = rms(a), rms(b)
    d = abs(a)-abs(b)
    return dict(n=n, bias=float(a.mean()) if n else None, sd=float(a.std(ddof=1)) if n>1 else None,
                rmse=r, baseline_rmse=t, delta=r-t if n else None,
                reduction=1-r/t if t else None, smaller=int(sum(d < -EPS)),
                ties=int(sum(abs(d) <= EPS)), larger=int(sum(d > EPS)),
                bias_sq=float(a.mean()**2) if n else None, var_pop=float(a.var()) if n else None,
                mse_gain=float(t*t-r*r) if n else None,
                bias_sq_gain=float(b.mean()**2-a.mean()**2) if n else None,
                variance_gain=float(b.var()-a.var()) if n else None)


def summarize(s, cols):
    def err(target, k):
        def single(x):
            return cols[k+"_"+x]-cols["R_"+x]
        if "-" not in target:
            return single(target)
        x, y = target.split("-")
        return (cols[k+"_"+x]-cols[k+"_"+y])-(cols["R_"+x]-cols["R_"+y])
    lines = []
    for target, method, base in arguments():
        v = compare(err(target, method), err(target, base))
        primary = (target, method) == ("S", "W500")
        lines.append(dict(stream=s, target=target, method=method, baseline=base, **v,
                          decision=decision(v["n"], v["delta"]) if primary else "descriptive"))
    a, b = err("S", "W500"), err("S", "C")
    leaves = []
    for j in range(200):
        x, y = np.delete(a, j), np.delete(b, j)
        ok = np.isfinite(x) & np.isfinite(y)
        n = int(ok.sum())
        leaves.append(dict(stream=s, omit_b=j, n=n, delta=rms(x[ok])-rms(y[ok]) if n else None))
    return lines, leaves
