"""仅用 Python 标准库与公开表复核第 019 轮。"""
import csv
import hashlib
import itertools
import json
import math
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "reports"
BATCHES = list(itertools.product(("S", "T"), (5, 20), (0, 1)))
OLD_KEYS = set(itertools.product(range(2), range(200)))
PAIRS = ("AC", "VC", "DA", "DV", "WD", "WA")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def index(rows, keys, expected):
    output = {}
    for row in rows:
        key = tuple(int(row[k]) if k in ("stream", "r", "b", "omit_b") else row[k] for k in keys)
        check(key not in output, "duplicate key")
        output[key] = row
    check(set(output) == expected, "missing or unexpected keys")
    return output


def table(path, keys, expected):
    with path.open(encoding="utf8", newline="") as f:
        return index(csv.DictReader(f), keys.split(), expected)


def num(x):
    if x == "":
        return None
    v = float(x)
    check(math.isfinite(v), "nonfinite")
    return v


def bridge(x, f):
    if x is None or f is None:
        return None
    y = 2*f*math.sin(math.pi*min(1., max(-1., x))/6)
    return 6*math.asin(min(1., max(-1., y))/2)/math.pi


def verify_row(key, row, old, compare):
    method, r, s, b = key
    d = {k: num(v) for k, v in row.items() if k not in ("method", "reason")}
    ref = old["017" if method == "S" else "016"][s, b]["R_"+method]
    compare(d["R"], num(ref))
    fixed = method == "S" and r == 5
    if not fixed:
        check(d["Z"] is None and d["P"] is None, "extra P or Z")
    required = ["N", "K", "U", "theta", "rho", "F", "lambda", "u", "C", "A", "V", "D", "W", "R"]
    if fixed:
        required += ["P", "Z"]
    missing = [k for k in required if d[k] is None]
    check(int(d["valid"]) == int(not missing) and row["reason"] == ",".join(missing), "validity")
    for count in ("clip", "floor", "den_tiny", "den_nonpos", "z_inf", "z_nan", "invalid_q", "zero_g", "zero_v"):
        check(d[count] in range(2001), count)
    check(d["den_tiny"] <= d["z_nan"], "NaN count")
    if r == 5:
        w = old["018"][s, b]
        for k in ("u", "lambda", "z_nan", "z_inf", "den_tiny", "den_nonpos"):
            compare(d[k], num(w["lambda5" if k == "lambda" else k]))
        compare(d["W"], num(w["W500_"+method]))
        if fixed:
            for k in "NC":
                compare(d[k], num(old["017"][s, b][k+"_S"]))
        else:
            for k in ("N", "K", "U", "F", "rho", "theta", "C", "floor", "clip",
                      "fallback", "zero_g", "zero_v", "invalid_q"):
                compare(d[k], num(old["016"][s, b]["T_"+("Tauk" if k == "K" else k)]))
    n, k, u, rho, theta, lam = (d[x] for x in ("N", "K", "U", "rho", "theta", "lambda"))
    if None not in (n, k):
        compare(u, (101*n-3*k)/98)
    if rho is not None and theta is not None:
        compare(d["fallback"], int(abs(rho) <= 1e-12))
        compare(d["F"], 1. if abs(rho) <= 1e-12 else theta/rho)
    scale = math.sqrt(1+lam/r) if lam is not None and 1+lam/r >= 0 else None
    compare(d["u"], scale)
    for label, x, f in (("C", u, d["F"]), ("A", n, d["F"]), ("V", u, scale), ("D", n, scale)):
        compare(d[label], bridge(x, f))
    compare(d["W"], n*scale if None not in (n, scale) else None)
    if fixed and None not in (u, k):
        compare(d["Z"], (298*u+3*k)/301)
    return d


def rmse(a):
    return math.sqrt(math.fsum(v*v for v in a)/len(a)) if a else None


def residual(row, name, target="R"):
    return None if None in (row[name], row[target]) else row[name]-row[target]


def paired(rows, pair):
    target = "P" if pair == "ZN" else "R"
    tuples = [(residual(x, pair[0], target), residual(x, pair[1], target)) for x in rows]
    return [(a, c) for a, c in tuples if None not in (a, c)]


def wins(p):
    diff = [abs(a)-abs(b) for a, b in p]
    return dict(n=len(p), smaller=sum(x < -1e-12 for x in diff),
                larger=sum(x > 1e-12 for x in diff), ties=sum(abs(x) <= 1e-12 for x in diff))


def metrics(p):
    out = wins(p)
    for prefix, series in (("", [a for a, _ in p]), ("base_", [c for _, c in p])):
        mean = st.mean(series) if series else None
        out.update({prefix+"bias": mean, prefix+"sd": st.stdev(series) if len(p)>1 else None,
                    prefix+"rmse": rmse(series), prefix+"var_pop": st.pvariance(series) if p else None,
                    prefix+"bias_sq": mean**2 if p else None})
    a, c = out["rmse"], out["base_rmse"]
    out.update(delta=a-c if p else None, reduction=(c-a)/c if c else None,
               mse_gain=st.mean(y*y-x*x for x, y in p) if p else None,
               bias_sq_gain=out["base_bias_sq"]-out["bias_sq"] if p else None,
               var_gain=out["base_var_pop"]-out["var_pop"] if p else None)
    return out


def decide(full):
    if len(full) != 2 or any(None in pair for pair in full):
        return "incomplete"
    if not all(a < 0 for a, _ in full):
        return "stop"
    return "reversal" if all(b > 0 for _, b in full) else "low_only"


def rebuild(folder):
    old = {tag: table(ROOT/tag/"repeat.csv", "stream b", OLD_KEYS) for tag in ("016", "017", "018")}
    keys = "method r stream"
    data = table(folder/"repeat.csv", keys+" b", {(*k, b) for k in BATCHES for b in range(200)})
    want = {(*k, pair) for k in BATCHES for pair in PAIRS}
    want.update({("S", 5, s, "ZN") for s in (0, 1)})
    summary = table(folder/"summary.csv", keys+" comparison", want)
    paths = table(folder/"paths.csv", keys, set(BATCHES))
    groups = table(folder/"groups.csv", keys+" group",
                   {(*k, g) for k in BATCHES for g in ("over", "tie", "under")})
    leaves = table(folder/"leave_one.csv", "stream omit_b", OLD_KEYS)
    errors = []
    def compare(x, y):
        if x is None or y is None:
            check(x is y, "missing")
        else:
            errors.append(abs(x-y))
            check(errors[-1] <= 1e-12, f"mismatch {x} vs {y}")
    def match(record, stats):
        for k, value in stats.items():
            compare(value, num(record[k]))
    batches = {}
    full = {}
    for key in BATCHES:
        method, r, s = key
        rows = [verify_row((*key, b), data[*key, b], old, compare) for b in range(200)]
        batches[key] = rows
        if s:
            check(all(x["R"] == y["R"] for x, y in zip(rows, batches[method, r, 0])), "reference")
        if r == 20:
            check(all(x["R"] == y["R"] for x, y in zip(rows, batches[method, 5, s])), "reference r")
        if method == "T":
            for a, b in zip(rows, batches["S", r, s]):
                for field in ("lambda", "u", "den_tiny", "den_nonpos", "z_nan", "z_inf", "floor"):
                    compare(a[field], b[field])
        for pair in PAIRS+(("ZN",) if key[:2] == ("S", 5) else ()):
            stats = metrics(paired(rows, pair))
            record = summary[*key, pair]
            check(record["target"] == ("P" if pair == "ZN" else "R"), "target")
            match(record, stats)
            if stats["n"]:
                compare(stats["mse_gain"], stats["bias_sq_gain"]+stats["var_gain"])
                compare(stats["rmse"]**2, stats["bias_sq"]+stats["var_pop"])
            if pair == "AC" and method == "S":
                full[s, r] = stats["delta"] if stats["n"] == 200 else None
        selected = [x for x in rows if all(x[k] is not None for k in "CAVDWR")]
        path = {"n": len(selected)}
        for a, b in ("CA", "AD", "CV", "VD", "DW", "CW"):
            path[a+b] = (st.mean(residual(v, a)**2-residual(v, b)**2 for v in selected)
                         if selected else None)
        match(paths[key], path)
        if selected:
            for a, b in (("CA", "AD"), ("CV", "VD")):
                compare(path[a]+path[b]+path["DW"], path["CW"])
        grouped = dict(over=[], under=[], tie=[])
        for row in rows:
            d = residual(row, "C")
            if d is not None:
                grouped["over" if d > 1e-12 else "under" if d < -1e-12 else "tie"].append(row)
        for g, sub in grouped.items():
            rec = groups[*key, g]
            compare(int(rec["total"]), len(sub))
            for label in "AW":
                stats = wins(paired(sub, label+"C"))
                match(rec, {label+"_"+k: v if stats["n"] else None for k, v in stats.items()})

        for label in "AW":
            for k, v in wins(paired(rows, label+"C")).items():
                compare(v, sum(int(groups[*key, g][label+"_"+k] or 0) for g in grouped))
    streams = []
    for s in (0, 1):
        omitted = []
        for j in range(200):
            line = {}
            for r in (5, 20):
                block = batches["S", r, s]
                p = paired(block[:j]+block[j+1:], "AC")
                line[f"n{r}"] = len(p)
                line[f"delta{r}"] = (rmse([x for x, _ in p])-rmse([y for _, y in p])
                                    if len(p) == 199 else None)
            line["change"] = (None if None in (line["delta20"], line["delta5"]) else
                              line["delta20"]-line["delta5"])
            match(leaves[s, j], line)
            omitted.append(line)
        a, b = full[s, 5], full[s, 20]
        stream = {}
        for name, total in (("delta5", a), ("delta20", b),
                            ("change", b-a if None not in (a, b) else None)):
            v = [x[name] for x in omitted if x[name] is not None]
            stream[name] = dict(full=total, n=len(v), minimum=min(v, default=None),
                                maximum=max(v, default=None), negative=sum(x < 0 for x in v),
                                positive=sum(x > 0 for x in v), zero=v.count(0),
                                flips=sum(x*total < 0 for x in v) if total is not None else None)
        streams.append(stream)
    return dict(decision=decide([(full[s, 5], full[s, 20]) for s in (0, 1)]),
                streams=streams, comparisons=len(errors), max_abs_diff=max(errors))


def verify(folder):
    c = json.loads((folder/"checks.json").read_bytes())
    lock = c["frozen"]
    blob = (json.dumps(lock, indent=2, sort_keys=True)+"\n").encode()
    check(hashlib.sha256(blob).hexdigest() == c["lock_sha256"] == c["receipt"]["binding"], "lock")
    for name, sha in c["csv_sha256"].items():
        check(hashlib.sha256((folder/name).read_bytes()).hexdigest() == sha, name)
    for tag, sha in lock["repeat"].items():
        check(hashlib.sha256((ROOT/tag/"repeat.csv").read_bytes()).hexdigest() == sha, tag)
    outcome = rebuild(folder)
    saved = c["public_rebuild"]
    check(outcome["decision"] == saved["decision"], "decision")
    for i, stream in enumerate(outcome["streams"]):
        for name, values in stream.items():
            for key, v in values.items():
                w = saved["streams"][i][name][key]
                check(v == w or (None not in (v, w) and abs(v-w) <= 1e-12), "leave-one")
    return outcome


if __name__ == "__main__":
    print(json.dumps(verify(ROOT/"019"), indent=2))
