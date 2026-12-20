"""017 校准、预测和评分。预测不接收参考值。"""
import math

import numpy as np

from freeze017 import FIXED, require

METHODS = ("N_S", "C_S", "Q", "W", "old_C", "old_R")
CELLS = tuple(f"E_{i}{j}" for i in range(3) for j in range(3))
EPS = 1e-12


def finite(x):
    return x is not None and math.isfinite(x)


def number(x):
    return float(x) if finite(x) else None


def noise(h, v):
    den = v-h/15
    tiny = abs(den) < EPS
    with np.errstate(invalid="ignore", divide="ignore"):
        z = h/np.where(tiny, np.nan, den)
    lam = None if np.isnan(z).all() else number(np.nanmedian(z))
    return {"lambda": lam, "den_tiny": int(tiny.sum()), "den_nonpos": int((den <= 0).sum()),
            "lambda_nan": int(np.isnan(z).sum()), "lambda_inf": int(np.isinf(z).sum())}


def calibrate(l, cells):
    require(len(cells) == 9, "nine cells")
    m = number(np.mean(cells)) if all(map(finite, cells)) else None
    k = number(l/m) if finite(l) and finite(m) and abs(m) > EPS else None
    return m, k


def predict(n, k, lam):
    def product(x):
        return number(x*n) if finite(x) and finite(n) else None
    scale = math.sqrt(1+lam/5) if finite(lam) and 1+lam/5 >= 0 else None
    return dict(Q=product(k), W=product(scale), old_C=product(FIXED[0]), old_R=product(FIXED[1]))


def score_row(s, b, cal, est, ref):
    row = dict(stream=s, b=b, **cal, **est)
    row["M"], row["K"] = calibrate(row["L"], [row[c] for c in CELLS])
    row.update(predict(row["N_S"], row["K"], row["lambda"]))
    row["R_S"] = ref
    reasons = [k for k, val in row.items() if not finite(val)]
    if finite(row["M"]) and abs(row["M"]) <= EPS:
        reasons.append("small_M")
    row["valid_primary"] = int(all(finite(row[k]) for k in ("C_S", "Q", "R_S")))
    row["valid_noise"] = int(all(finite(row[k]) for k in ("W", "Q", "R_S")))
    row["valid"] = int(not reasons)
    row["reason"] = ",".join(reasons)
    return row


def decision(n, delta):
    if n != 200 or not finite(delta):
        return "incomplete"
    return "lower" if delta < 0 else "not_lower"


def rms(x):
    return float(np.sqrt(np.mean(x*x))) if len(x) else None


def summary(s, rows):
    require([(r["stream"], r["b"]) for r in rows] == [(s, b) for b in range(200)], "keys")
    def col(name):
        return np.asarray([r[name] for r in rows], dtype=float)
    ref, c, q = map(col, ("R_S", "C_S", "Q"))
    k = col("K")
    k = k[np.isfinite(k)]
    stats = dict(stream=s, total=len(rows), valid=int(col("valid").sum()))
    for name in ("C_S", "W"):
        x = col(name)
        ok = np.isfinite(ref) & np.isfinite(q) & np.isfinite(x)
        a, b = (q-ref)[ok], (x-ref)[ok]
        delta = rms(a)-rms(b) if len(a) else None
        d = abs(a)-abs(b)
        prefix = "Q_vs_"+name+"_"
        stats.update({prefix+"n": len(d), prefix+"delta_rmse": delta,
                      prefix+"decision": decision(len(d), delta),
                      prefix+"smaller": int((d < -EPS).sum()), prefix+"larger": int((d > EPS).sum()),
                      prefix+"ties": int((abs(d) <= EPS).sum())})
    for name in METHODS:
        x = col(name)
        err = (x-ref)[np.isfinite(x) & np.isfinite(ref)]
        dist = (x-c)[np.isfinite(x) & np.isfinite(c)]
        stats.update({name+"_n": len(err), name+"_bias": float(err.mean()) if len(err) else None,
                      name+"_sd": float(err.std(ddof=1)) if len(err)>1 else None,
                      name+"_rmse": rms(err), name+"_n_C": len(dist), name+"_rms_C": rms(dist)})
    stats.update(K_n=len(k), K_undefined=len(rows)-len(k), K_mean=float(k.mean()) if len(k) else None,
                 K_sd=float(k.std(ddof=1)) if len(k)>1 else None)
    for p in (10, 50, 90):
        stats[f"K_p{p}"] = float(np.percentile(k, p)) if len(k) else None
    for name in ("den_tiny", "den_nonpos", "lambda_nan", "lambda_inf"):
        stats[name+"_total"] = int(col(name).sum())
    for name in ("lambda", "W", "M", "L"):
        stats[name+"_undefined"] = int((~np.isfinite(col(name))).sum())
    return stats
