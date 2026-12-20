"""019 主判定、同步去一和分解。"""
import math

import numpy as np

from inputs015 import require

PAIRS = ("AC", "VC", "DA", "DV", "WD", "WA")
EPS = 1e-12


def verdict(deltas):
    if len(deltas) != 2 or any(len(row) != 2 or any(x is None or not math.isfinite(x)
                                                    for x in row) for row in deltas):
        return "incomplete"
    if any(a >= 0 for a, _ in deltas):
        return "stop"
    return "reversal" if all(b > 0 for _, b in deltas) else "low_only"


def rms(x):
    return float(np.sqrt(np.mean(x*x))) if len(x) else None


def compare(a, c):
    ok = np.isfinite(a) & np.isfinite(c)
    x, y = a[ok], c[ok]
    n = len(x)
    d = abs(x)-abs(y)
    row = dict(n=n, smaller=int((d < -EPS).sum()), ties=int((abs(d) <= EPS).sum()),
               larger=int((d > EPS).sum()))
    for name, z in (("", x), ("base_", y)):
        row.update({name+"bias": float(z.mean()) if n else None,
                    name+"sd": float(z.std(ddof=1)) if n>1 else None,
                    name+"rmse": rms(z), name+"bias_sq": float(z.mean()**2) if n else None,
                    name+"var_pop": float(z.var()) if n else None})
    u, v = row["rmse"], row["base_rmse"]
    row.update(delta=u-v if n else None, reduction=1-u/v if v else None,
               mse_gain=v*v-u*u if n else None,
               bias_sq_gain=row["base_bias_sq"]-row["bias_sq"] if n else None,
               var_gain=row["base_var_pop"]-row["var_pop"] if n else None)
    return row


def paths(errors):
    ok = np.logical_and.reduce([np.isfinite(errors[k]) for k in "CAVDW"])
    n = int(ok.sum())
    ms = {k: float(np.mean(errors[k][ok]**2)) if n else None for k in "CAVDW"}
    row = {"n": n}
    for pair in ("CA", "AD", "CV", "VD", "DW", "CW"):
        row[pair] = ms[pair[0]]-ms[pair[1]] if n else None
    if n:
        for a, b in (("CA", "AD"), ("CV", "VD")):
            require(abs(row[a]+row[b]+row["DW"]-row["CW"]) <= EPS, "MSE path")
    return row


def grouped(err):
    c = err["C"]
    out = []
    for name, mask in (("over", c > EPS), ("tie", abs(c) <= EPS), ("under", c < -EPS)):
        row = dict(group=name, total=int(mask.sum()))
        for k in "AW":
            z = compare(err[k][mask], c[mask])
            for key in ("n", "smaller", "ties", "larger"):
                row[k+"_"+key] = z[key] if z["n"] else None
        out.append(row)
    return out


def summarize(rows):
    keyed = {(r["method"], r["r"], r["stream"], r["b"]): r for r in rows}
    require(len(rows) == len(keyed) == 1600, "keys")
    summaries, decomps, groups, leaves = [], [], [], []
    deltas = []
    for s in (0, 1):
        main = []
        errors = {}
        for method in ("S", "T"):
            for r in (5, 20):
                key = dict(method=method, r=r, stream=s)
                subset = [keyed[method, r, s, b] for b in range(200)]
                def col(name):
                    return np.array([x[name] for x in subset], dtype=float)
                err = {k: col(k)-col("R") for k in "CAVDW"}
                for pair in PAIRS:
                    a, c = pair
                    stats = compare(err[a], err[c])
                    summaries.append(dict(**key, comparison=pair, target="R", **stats))
                    if pair == "AC" and method == "S":
                        main.append(stats["delta"] if stats["n"] == 200 else None)
                        errors[r] = err
                decomps.append(dict(**key, **paths(err)))
                groups.extend(dict(**key, **x) for x in grouped(err))
                if method == "S" and r == 5:
                    summaries.append(dict(**key, comparison="ZN", target="P",
                                          **compare(col("Z")-col("P"), col("N")-col("P"))))
        deltas.append(main)
        for j in range(200):
            row = dict(stream=s, omit_b=j)
            for r in (5, 20):
                z = compare(np.delete(errors[r]["A"], j), np.delete(errors[r]["C"], j))
                row["n"+str(r)] = z["n"]
                row["delta"+str(r)] = z["delta"] if z["n"] == 199 else None
            row["change"] = (None if None in (row["delta5"], row["delta20"]) else
                             row["delta20"]-row["delta5"])
            leaves.append(row)
    return summaries, decomps, groups, leaves, verdict(deltas)
