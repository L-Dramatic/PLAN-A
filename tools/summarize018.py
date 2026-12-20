"""仅以标准库复核 018 与 015–017 公开表。无作者代码、训练读出或网络依赖。"""
import csv
import hashlib
import json
import math
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "reports"
KEYS = {(s, b) for s in range(2) for b in range(200)}
MAPPING = {"S": ("017", "N_S", "C_S", "R_S"), "T": ("016", "T_N", "T_C", "R_T"),
           "E": ("015", "naive", "corrected", "reference")}


def check(ok, label):
    if not ok:
        raise ValueError(label)


def table(path, fields, expected):
    with path.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    def key(r):
        return tuple(int(r[k]) if k in ("stream", "b", "omit_b") else r[k] for k in fields)
    data = {key(r): r for r in rows}
    check(len(data) == len(rows) and set(data) == expected, path.name+" keys")
    return data


def num(v):
    if v == "":
        return None
    x = float(v)
    check(math.isfinite(x), "nonfinite")
    return x


def rmse(x):
    return math.sqrt(math.fsum(v*v for v in x)/len(x)) if x else None


def diff(a, b):
    return a-b if a is not None and b is not None else None


def moments(x, y):
    pairs = [(a, b) for a, b in zip(x, y, strict=True) if a is not None and b is not None]
    a, b = [p[0] for p in pairs], [p[1] for p in pairs]
    d = [abs(i)-abs(j) for i, j in pairs]
    n = len(a)
    r, t = rmse(a), rmse(b)
    return dict(n=n, bias=st.mean(a) if n else None, sd=st.stdev(a) if n>1 else None, rmse=r,
                baseline_rmse=t, delta=diff(r, t), reduction=(t-r)/t if t else None,
                smaller=sum(v < -1e-12 for v in d), ties=sum(abs(v) <= 1e-12 for v in d),
                larger=sum(v > 1e-12 for v in d),
                bias_sq=st.mean(a)**2 if n else None, var_pop=st.pvariance(a) if n else None,
                mse_gain=st.mean(j*j-i*i for i, j in pairs) if n else None,
                bias_sq_gain=st.mean(b)**2-st.mean(a)**2 if n else None,
                variance_gain=st.pvariance(b)-st.pvariance(a) if n else None)


def verify_prediction(row, ordinary, compare):
    lam, scale = num(row["lambda5"]), num(row["u"])
    u = math.sqrt(1+lam/5) if lam is not None and lam >= -5 else None
    compare(u, scale)
    expected = "nonfinite_lambda" if lam is None else "invalid_sqrt" if u is None else ""
    check(all(0 <= int(row[k]) <= 2000 for k in ("den_tiny", "den_nonpos", "z_nan", "z_inf"))
          and int(row["den_tiny"]) <= int(row["z_nan"]), "noise counts")
    reasons = [expected] if expected else []
    for key in ("W500_S", "W500_E", "W500_T", "D5000", "D4500"):
        v = num(row[key])
        if key.startswith("W500_"):
            n = ordinary[key[-1]]
            pred = u*n if None not in (u, n) else None
            compare(pred if pred is not None and math.isfinite(pred) else None, v)
        check(int(row[key+"_valid"]) == int(v is not None), key+" validity")
        if v is None:
            reasons.append(key+"_nonfinite")
    check(row["reason"] == ",".join(reasons) and int(row["valid"]) == int(not reasons), "reason")


def comparison_keys():
    for x in ("S", "E", "T", "S-E", "S-T", "E-T"):
        for label in ("N", "C", "W500"):
            yield x, label, "C"
    for base in ("Q5000", "W5000"):
        yield "S", base, "C"
        yield "S", "D5000", base
        yield "S", "D4500", base


def rebuild(folder):
    raw = table(folder / "repeat.csv", ("stream", "b"), KEYS)
    old = {x: table(ROOT/tag/"repeat.csv", ("stream", "b"), KEYS)
           for x, (tag, *_) in MAPPING.items()}
    expected = {(s, *args) for s in (0, 1) for args in comparison_keys()}
    summary = table(folder / "summary.csv", ("stream", "target", "method", "baseline"), expected)
    leaves = table(folder / "leave_one.csv", ("stream", "omit_b"), KEYS)
    diffs, main = [], []
    def compare(a, b):
        if a is None or b is None:
            check(a is b, "missing")
        else:
            diffs.append(abs(a-b))
            check(diffs[-1] <= 1e-12, f"mismatch {a} {b}")

    for tag, (_, _, _, ref) in MAPPING.items():
        check(all(old[tag][0, b][ref] == old[tag][1, b][ref] for b in range(200)), "reference")
    for s in range(2):
        errors = {}
        for b in range(200):
            key = (s, b)
            row = raw[key]
            verify_prediction(row, {x: num(old[x][key][n]) for x, (_, n, *_) in MAPPING.items()},
                              compare)
            for x, (_, n, c, ref) in MAPPING.items():
                prev = old[x][key]
                r = num(prev[ref])
                vals = dict(N=num(prev[n]), C=num(prev[c]), W500=num(row["W500_"+x]))
                if x == "S":
                    vals.update(Q5000=num(prev["Q"]), W5000=num(prev["W"]),
                                D5000=num(row["D5000"]), D4500=num(row["D4500"]))
                for label, v in vals.items():
                    errors.setdefault((x, label), []).append(diff(v, r))

        def vector(target, method):
            if "-" not in target:
                return errors[target, method]
            x, y = target.split("-")
            return [diff(u, v) for u, v in zip(errors[x, method], errors[y, method])]

        for target, method, base in comparison_keys():
            entry = summary[s, target, method, base]
            a, c = vector(target, method), vector(target, base)
            stats = moments(a, c)
            for k, v in stats.items():
                compare(v, num(entry[k]))
            if stats["n"]:
                compare(stats["mse_gain"], stats["bias_sq_gain"]+stats["variance_gain"])
                compare(stats["rmse"]**2, stats["bias_sq"]+stats["var_pop"])
            if (target, method) != ("S", "W500"):
                check(entry["decision"] == "descriptive", "nonprimary")
                continue
            verdict = ("incomplete" if stats["n"] != 200 else
                       "retain" if stats["delta"] < 0 else "stop")
            check(entry["decision"] == verdict, "stream")
            ds = []
            for j in range(200):
                paired = [(u, v) for i, (u, v) in enumerate(zip(a, c))
                          if i != j and None not in (u, v)]
                delta = diff(rmse([u for u, v in paired]), rmse([v for u, v in paired]))
                check(len(paired) == int(leaves[s, j]["n"]), "omission count")
                compare(delta, num(leaves[s, j]["delta"]))
                if delta is not None:
                    ds.append(delta)
            main.append(dict(stream=s, decision=verdict, n=stats["n"], delta=stats["delta"],
                             omit_min=min(ds, default=None), omit_max=max(ds, default=None),
                             negative=sum(v < 0 for v in ds), positive=sum(v > 0 for v in ds),
                             zero=ds.count(0.)))
    outcomes = [r["decision"] for r in main]
    verdict = ("incomplete" if "incomplete" in outcomes else "stop" if "stop" in outcomes else "retain")
    return dict(decision=verdict, streams=main, comparisons=len(diffs), max_abs_diff=max(diffs))


if __name__ == "__main__":
    folder = ROOT / "018"
    checks = json.loads((folder / "checks.json").read_bytes())
    lock = checks["frozen"]
    check(hashlib.sha256((json.dumps(lock, indent=2, sort_keys=True)+"\n").encode()).hexdigest()
          == checks["lock_sha256"], "lock")
    for path, pin in ([(folder / f, h) for f, h in checks["csv_sha256"].items()] +
                      [(ROOT / tag / "repeat.csv", h) for tag, h in lock["history"].items()]):
        check(hashlib.sha256(path.read_bytes()).hexdigest() == pin, path.name)
    result = rebuild(folder)
    check(result["decision"] == checks["public_rebuild"]["decision"], "global")
    print(json.dumps(result, indent=2, allow_nan=False))
