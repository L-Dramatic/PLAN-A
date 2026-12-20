"""016 公共复核。标准库读取 015、016 逐重复表，不加载模型、缓存或作者代码。"""
import csv
import hashlib
import json
import math
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    keys = [(int(r["stream"]), int(r["b"])) for r in rows]
    check(keys == [(s, b) for s in range(2) for b in range(200)], "pairing keys")
    return rows


def diff(a, b):
    return [x-y for x, y in zip(a, b, strict=True)]


def rms(x):
    return math.sqrt(st.mean([v*v for v in x]))


def quantile(x, p):
    values = sorted(x)
    pos = (len(x)-1)*p/100
    j = int(pos)
    return values[j]+(pos-j)*(values[math.ceil(pos)]-values[j])


def bridge(u, f):
    h = 2*math.sin(math.pi*max(-1., min(1., u))/6)
    return 6/math.pi*math.asin(max(-1., min(1., f*h))/2)


def calibration(old):
    n, c, ref = [[float(r[k]) for r in old] for k in ("naive", "corrected", "reference")]
    check(ref[:200] == ref[200:] and min(n) > 0, "old pairing")
    ratio = [st.mean(c[i:i+200])/st.mean(n[i:i+200]) for i in (0, 200)]
    check(abs(ratio[0]-1.3086694809972839) <= 1e-12, "k")
    x, y = diff(n[:200], n[200:]), diff(c[:200], c[200:])
    diag = dict(wider=sum(abs(b) > abs(a) for a, b in zip(x, y)), rms_N=rms(x),
                rms_C=rms(y), rescaled=rms([v/1.309 for v in y]), streams=[])
    for s in (0, 1):
        a, b, r = [t[200*s:200*(s+1)] for t in (n, c, ref)]
        z = [j/i for i, j in zip(a, b)]
        diag["streams"].append(dict(k=ratio[s], mean_ratio=st.mean(z), sd_ratio=st.stdev(z),
            corr=st.correlation(a, b), rmse_N=rms(diff(a, r)), rmse_C=rms(diff(b, r)),
            rmse_opposite=rms(diff([ratio[1-s]*v for v in a], r)),
            min_abs_N=min(map(abs, diff(a, r))), max_abs_C=max(map(abs, diff(b, r)))))
    return diag


def verify_pair(row, old, k, compare):
    check(row["paired"] == "1" and row["stream"] == old["stream"]
          and row["b"] == old["b"], "misaligned")
    if row["valid"] != "1":
        check(row["valid"] == "0" and row["reason"], "missing reason")
        return
    check(row["reason"] == "", "unexpected reason")
    r = {name: float(v) for name, v in row.items() if name != "reason"}
    check(all(map(math.isfinite, r.values())), "nonfinite")
    compare(r["P"], k*r["T_N"])
    compare(r["S"], bridge(r["T_U"], r["E_F"]))
    for key in ("mean_a", "floor", "zero_v"):
        compare(r["E_"+key], r["T_"+key])
    for method in ("E_", "T_"):
        def val(key):
            return r[method+key]
        for key, col in (("N", "naive"), ("C", "corrected")):
            if method == "E_":
                compare(val("check_"+key), float(old[col]))
            err = abs(val(key)-val("check_"+key))
            compare(err, val("diff_"+key))
            check(err <= 1e-10, "author")
        u = (101*val("N")-3*val("Tauk"))/98
        rho = val("rho")
        theta = val("mean_a")*rho+val("cov")+val("mean_l")
        fallback = abs(rho) <= 1e-12
        f = 1. if fallback else val("theta")/rho
        compare(val("U"), u)
        compare(val("theta"), theta)
        compare(val("theta_diff"), abs(theta-val("theta")))
        compare(val("fallback"), int(fallback))
        compare(val("F"), f)
        compare(val("C"), bridge(u, f))
        check(0 <= val("query_diff") <= 1e-10 and 0 <= val("theta_diff") <= 1e-10,
              "query check")


def stream(batch, k):
    n = sum(r["valid"] == "1" for r in batch)
    res = dict(total=200, valid=n, decision="incomplete")
    if n != 200:
        return res
    def col(name):
        return [float(r[name]) for r in batch]
    nt, ct, p, ref, swap, ne, ce = map(col, ("T_N", "T_C", "P", "R_T", "S", "E_N", "E_C"))
    gap = diff(p, ct)
    a, b, d = rms(gap), rms(diff(ct, ref)), rms(diff(ct, nt))
    res.update(A=a, B=b, D=d, decision="retain" if a < min(b, d) else "reject",
               ref_mean=st.mean(ref), ref_sd=st.stdev(ref))
    for name, vals in (("N", nt), ("C", ct), ("P", p)):
        err = diff(vals, ref)
        res.update({name+"_bias": st.mean(err), name+"_sd": st.stdev(err), name+"_rmse": rms(err)})
    mag = list(map(abs, gap))
    compare = [abs(x-z)-abs(y-z) for x, y, z in zip(p, ct, ref)]
    cross = [(v-w)-(k*(t-e)+(v-k*t)-(w-k*e)) for v, w, t, e in zip(ct, ce, nt, ne)]
    x, y = diff(ct, swap), diff(swap, p)
    res.update(gap_mean=st.mean(gap), gap_sd=st.stdev(gap), abs_gap_p50=st.median(mag),
               abs_gap_p90=quantile(mag, 90), abs_gap_max=max(mag),
               gap_positive=sum(v > 0 for v in gap), gap_negative=sum(v < 0 for v in gap),
               gap_equal=gap.count(0.), P_closer=sum(v < 0 for v in compare),
               P_farther=sum(v > 0 for v in compare), cross_identity=max(map(abs, cross)),
               swap_rms=rms(x), CS_mean=st.mean(x), SP_mean=st.mean(y),
               CS_var=st.variance(x), SP_var=st.variance(y), CS_SP_cov=st.covariance(x, y),
               swap_identity=max(abs(u+v+w) for u, v, w in zip(gap, x, y)))
    check(max(res["swap_identity"], res["cross_identity"]) <= 1e-10, "identities")
    check(abs(st.variance(gap)-st.variance(x)-st.variance(y)-2*st.covariance(x, y)) <= 1e-14,
          "variance identity")
    for prefix in ("E_", "T_"):
        def get(key):
            return col(prefix+key)
        for name in ("mean_a", "cov", "mean_l", "rho", "theta", "F"):
            res[prefix+name+"_mean"] = st.mean(get(name))
        for name in ("floor", "clip", "invalid_q", "fallback", "zero_g", "zero_v"):
            res[prefix+name+"_total"] = int(sum(get(name)))
        for name in ("diff_N", "diff_C", "theta_diff", "query_diff"):
            res[prefix+name+"_max"] = max(get(name))
        if not any(get("fallback")):
            for name in ("cov", "mean_l"):
                res[prefix+name+"_over_rho"] = st.mean(v/r for v, r in zip(get(name), get("rho")))
        for name, values in (("UN", diff(get("U"), get("N"))), ("CU", diff(get("C"), get("U")))):
            base = prefix+name+"_"
            res[base+"mean"], res[base+"sd"] = st.mean(values), st.stdev(values)
            for p in (10, 50, 90):
                res[base+"p"+str(p)] = quantile(values, p)
    return res


def rebuild(folder, lock):
    old = read(ROOT / "reports/015/repeat.csv")
    new = read(folder / "repeat.csv")
    errors = []
    def compare(v, w):
        err = abs(v-w)
        check(err <= 1e-12, f"rebuild mismatch {v} vs {w}")
        errors.append(err)
    diag = calibration(old)
    k = lock["k"]
    check(k == 1.3086694809972839, "frozen k")
    compare(k, diag["streams"][0]["k"])
    prior = lock["diagnostics015"]
    for key in diag.keys()-{"streams"}:
        compare(diag[key], prior[key])
    for i, d in enumerate(diag["streams"]):
        for key, v in d.items():
            compare(v, prior["streams"][i][key])
    for r, prev in zip(new, old, strict=True):
        verify_pair(r, prev, k, compare)
    check(all(new[b]["R_T"] == new[200+b]["R_T"] for b in range(200)), "T references")
    with (folder / "summary.csv").open(encoding="utf8", newline="") as f:
        summary = list(csv.DictReader(f))
    check([r["stream"] for r in summary] == ["0", "1"], "summary")
    decisions = []
    for i, row in enumerate(summary):
        vals = stream(new[i*200:i*200+200], k)
        decisions.append(vals["decision"])
        check(row["decision"] == vals["decision"], "decision")
        if vals["valid"] == 200:
            check(set(vals) == set(row)-{"stream"}, "summary fields")
        for key, v in vals.items():
            if key != "decision":
                compare(v, float(row[key]))
    outcome = ("incomplete" if "incomplete" in decisions else
               "retain" if decisions == ["retain"]*2 else "reject")
    return dict(decision=outcome, by_stream=decisions, k_rebuilt=diag["streams"][0]["k"],
                comparisons=len(errors), max_abs_diff=max(errors))


def main():
    folder = ROOT / "reports/016"
    checks = json.loads((folder / "checks.json").read_bytes())
    lock = checks["frozen"]
    def fingerprint(obj):
        return hashlib.sha256((json.dumps(obj, indent=2, sort_keys=True)+"\n").encode()).hexdigest()
    check(fingerprint(lock) == checks["lock_sha256"], "run lock")
    if "initial_lock_sha256" in checks:
        initial = dict(lock, drivers={**lock["drivers"], "run016.py": checks["initial_driver_sha256"]})
        check(fingerprint(initial) == checks["initial_lock_sha256"], "initial lock")
    for path, pin in [(folder / f, h) for f, h in checks["csv_sha256"].items()] + [
            (ROOT / "reports/015/repeat.csv", lock["prior_repeat"])]:
        check(hashlib.sha256(path.read_bytes()).hexdigest() == pin, path.name)
    result = rebuild(folder, lock)
    check(result["decision"] == checks["public_rebuild"]["decision"], "global decision")
    print(json.dumps(result, indent=2))
    rows = read(folder / "repeat.csv")
    for i in (0, 1):
        print("stream", i, json.dumps(stream(rows[i*200:i*200+200], lock["k"]), indent=2))


if __name__ == "__main__":
    main()
