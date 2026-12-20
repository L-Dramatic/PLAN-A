"""仅从公开表复核 017，不依赖 NumPy、作者代码或训练缓存。"""
import csv
import hashlib
import json
import math
import statistics as st
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[1] / "reports/017"
HISTORY = (1.3086694809972839, 1.2999454879371986)


def check(ok, label):
    if not ok:
        raise ValueError(label)


def number(s):
    if s == "":
        return None
    x = float(s)
    check(math.isfinite(x), "nonfinite field")
    return x


def read(folder, name):
    with (folder / name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def pairs(rows):
    check([(int(r["stream"]), int(r["b"])) for r in rows] ==
          [(s, b) for s in range(2) for b in range(200)], "missing, duplicate or reordered")
    check(all(r["R_S"] == t["R_S"] for r, t in zip(rows[:200], rows[200:], strict=True)),
          "reference differs")


def combine(states):
    check(len(states) == 2, "two streams")
    if "incomplete" in states:
        return "incomplete"
    return "retain" if states == ["lower", "lower"] else "stop"


def row_check(row, compare):
    data = {key: number(v) for key, v in row.items() if key != "reason"}
    cells = [data[f"E_{i}{j}"] for i in range(3) for j in range(3)]
    m = st.mean(cells) if None not in cells else None
    l, n, lam = data["L"], data["N_S"], data["lambda"]
    k = l/m if m is not None and abs(m) > 1e-12 and l is not None else None
    w = math.sqrt(1+lam/5)*n if n is not None and lam is not None and lam >= -5 else None
    compare(m, data["M"])
    compare(k, data["K"])
    compare(w, data["W"])
    compare(n*k if n is not None and k is not None else None, data["Q"])
    for j, key in enumerate(("old_C", "old_R")):
        compare(n*HISTORY[j] if n is not None else None, data[key])
    for key in ("den_tiny", "den_nonpos", "lambda_nan", "lambda_inf"):
        check(data[key] in range(2001), key)
    check(data["den_tiny"] <= data["lambda_nan"], "missing noise")
    if data["lambda_nan"] == 2000:
        check(lam is None, "lambda undefined")
    check(data["valid_primary"] == int(None not in (data["Q"], data["C_S"], data["R_S"])),
          "primary completeness")
    check(data["valid_noise"] == int(None not in (data["Q"], data["W"], data["R_S"])),
          "noise completeness")
    missing = [key for key, v in data.items() if v is None]
    if m is not None and abs(m) <= 1e-12:
        missing.append("small_M")
    check(data["valid"] == int(not missing) and row["reason"] == ",".join(missing), "reason")
    return data


def rms(x):
    return math.sqrt(st.mean(v**2 for v in x)) if x else None


def quantile(x, p):
    if not x:
        return None
    a = sorted(x)
    t = (len(a)-1)*p/100
    j = int(t)
    return a[j]+(t-j)*(a[math.ceil(t)]-a[j])


def stream(rows):
    result = dict(total=len(rows), valid=sum(int(r["valid"]) for r in rows))
    for name in ("N_S", "C_S", "Q", "W", "old_C", "old_R"):
        errors = [r[name]-r["R_S"] for r in rows if None not in (r[name], r["R_S"])]
        diff = [r[name]-r["C_S"] for r in rows if None not in (r[name], r["C_S"])]
        result.update({name+"_n": len(errors), name+"_bias": st.mean(errors) if errors else None,
                       name+"_sd": st.stdev(errors) if len(errors)>1 else None,
                       name+"_rmse": rms(errors), name+"_n_C": len(diff), name+"_rms_C": rms(diff)})
    for key in ("C_S", "W"):
        prefix = "Q_vs_"+key+"_"
        pairs = [(r["Q"]-r["R_S"], r[key]-r["R_S"]) for r in rows
                 if None not in (r["Q"], r[key], r["R_S"])]
        delta = rms([a for a, b in pairs])-rms([b for a, b in pairs]) if pairs else None
        flags = [abs(a)-abs(b) for a, b in pairs]
        result.update({prefix+"n": len(pairs), prefix+"delta_rmse": delta,
                       prefix+"decision": ("incomplete" if len(pairs) != 200 else
                                           "lower" if delta < 0 else "not_lower"),
                       prefix+"smaller": sum(v < -1e-12 for v in flags),
                       prefix+"larger": sum(v > 1e-12 for v in flags),
                       prefix+"ties": sum(abs(v) <= 1e-12 for v in flags)})
    k = [r["K"] for r in rows if r["K"] is not None]
    result.update(K_n=len(k), K_undefined=len(rows)-len(k), K_mean=st.mean(k) if k else None,
                  K_sd=st.stdev(k) if len(k)>1 else None)
    for p in (10, 50, 90):
        result[f"K_p{p}"] = quantile(k, p)
    for key in ("den_tiny", "den_nonpos", "lambda_nan", "lambda_inf"):
        result[key+"_total"] = sum(int(r[key]) for r in rows)
    for key in ("lambda", "W", "M", "L"):
        result[key+"_undefined"] = sum(r[key] is None for r in rows)
    return result


def rebuild(folder):
    raw = read(folder, "repeat.csv")
    pairs(raw)
    diffs = []
    def compare(x, y):
        if x is None or y is None:
            check(x is y, "missing")
        else:
            d = abs(x-y)
            check(d <= 1e-12, f"mismatch {x} vs {y}")
            diffs.append(d)
    rows = [row_check(r, compare) for r in raw]
    stats = [stream(rows[:200]), stream(rows[200:])]
    summary = read(folder, "summary.csv")
    check([r["stream"] for r in summary] == ["0", "1"], "summary keys")
    for rec, computed in zip(summary, stats):
        check(set(rec)-{"stream"} == set(computed), "fields")
        for key, v in computed.items():
            if key.endswith("_decision"):
                check(rec[key] == v, key)
            else:
                compare(v, number(rec[key]))
    return dict(primary=combine([r["Q_vs_C_S_decision"] for r in stats]),
                noise=combine([r["Q_vs_W_decision"] for r in stats]),
                max_abs_diff=max(diffs), comparisons=len(diffs)), stats


if __name__ == "__main__":
    c = json.loads((FOLDER / "checks.json").read_bytes())
    for name, pin in c["csv_sha256"].items():
        check(hashlib.sha256((FOLDER / name).read_bytes()).hexdigest() == pin, name)
    def fingerprint(obj):
        return hashlib.sha256((json.dumps(obj, sort_keys=True, indent=2)+"\n").encode()).hexdigest()
    lock = c["frozen"]
    check(fingerprint(lock) == c["lock_sha256"], "freeze")
    if "initial_lock_sha256" in c:
        first = dict(lock, scripts={**lock["scripts"], "freeze017.py": c["initial_script_sha256"]})
        check(fingerprint(first) == c["initial_lock_sha256"], "initial freeze")
    audit, stats = rebuild(FOLDER)
    for k in ("primary", "noise"):
        check(audit[k] == c["public_rebuild"][k], k)
    print(json.dumps([audit, *stats], indent=2, allow_nan=False))
