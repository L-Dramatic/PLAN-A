"""020 固定统计。先计算无参考主判据，评分另行调用。"""
import itertools

import numpy as np

from inputs015 import require
from metrics019 import compare, EPS

NAMES = ("C", "A", "H", "G", "L", "D", "theta")
BATCH = list(itertools.product("ST", (0, 1)))
KEYS = list(itertools.product("ST", (5, 20), (0, 1), range(200)))


def index(rows):
    keyed = {(x["method"], x["r"], x["stream"], x["b"]): x for x in rows}
    require(len(rows)==len(keyed) and set(keyed)==set(KEYS) and all(x["m"]==200 for x in rows),
            "invalid keys")
    return keyed


def gap(x, y):
    a, b = float(x.mean()), float(y.mean())
    return a/b-1 if np.isfinite(a) and np.isfinite(b) and abs(b)>EPS else None


def criteria(c, h, g, n):
    if n != 200 or None in (c, h, g):
        return dict(c_positive=None, vs_C=None, vs_G=None, minimum=None, passed=None)
    margins = [c, abs(c)-abs(h), abs(g)-abs(h)]
    return dict(c_positive=c, vs_C=margins[1], vs_G=margins[2], minimum=min(margins),
                passed=int(min(margins)>0))


def verdict(flags):
    return "incomplete" if len(flags)!=2 or None in flags else "retain" if all(flags) else "stop"


def primary(rows):
    keyed = index(rows)
    stats, leaves, gates = [], [], []
    for method, s in BATCH:
        key = dict(method=method, stream=s)
        block = [[keyed[method, r, s, b] for b in range(200)] for r in (5, 20)]
        ok = np.array([[x["valid"] for x in v] for v in block], dtype=bool).all(0)
        n = int(ok.sum())
        values, gaps = {}, {}
        for name in NAMES:
            x, y = np.array([[x[name] for x in v] for v in block], dtype=float)[:, ok]
            d = x-y
            gaps[name] = gap(x, y) if n else None
            values[name] = x, y
            stats.append(dict(**key, score=name, n=n, mean5=float(x.mean()) if n else None,
                mean20=float(y.mean()) if n else None, g=gaps[name],
                diff_mean=float(d.mean()) if n else None, diff_sd=float(d.std(ddof=1)) if n>1 else None,
                diff_rms=float(np.sqrt(np.mean(d*d))) if n else None, positive=int((d>0).sum()),
                negative=int((d<0).sum()), zero=int((d==0).sum())))
        if None not in (gaps["C"], gaps["L"]):
            require(abs(gaps["C"]-gaps["L"]) <= EPS, "L")
        full = criteria(*(gaps[k] for k in "CHG"), n)
        gates.append(dict(**key, n=n, **full))
        for j in range(200):
            keep = np.flatnonzero(ok) != j
            size = int(keep.sum())
            gs = [gap(x[keep], y[keep]) if size else None for x, y in (values[k] for k in "CHG")]
            # 同步去一要求剩下 199 对，且不挽救全样本缺失。
            sub = criteria(*gs, size+1)
            flips = {k+"_flip": int(sub[k]*full[k]<0) if None not in (sub[k], full[k]) else None
                     for k in ("c_positive", "vs_C", "vs_G")}
            leaves.append(dict(**key, omit_b=j, n=size, g_C=gs[0], g_H=gs[1], g_G=gs[2], **sub, **flips))
    return dict(decision=verdict([x["passed"] for x in gates if x["method"]=="S"]),
                gates=gates), stats, leaves


def scores(rows):
    keyed = index(rows)
    out = []
    for method, s in BATCH:
        for r in (5, 20):
            sub = [keyed[method, r, s, b] for b in range(200)]
            def err(name):
                return np.array([x[name]-x["R"] if x["valid"] and x["R"] is not None else np.nan
                                 for x in sub])
            for name in "AHGLD":
                rec = compare(err(name), err("C"))
                rec["mse_delta"] = -rec.pop("mse_gain") if rec["n"] else None
                rec.pop("mse_gain", None)
                out.append(dict(method=method, r=r, stream=s, score=name, **rec))
    return out
