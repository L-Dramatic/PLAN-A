"""只用标准库和 015 公开表重建。无第三方代码、缓存或网络依赖。"""
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

METHODS = ("naive", "corrected")


def check(ok, label):
    if not ok:
        raise ValueError(label)


def number(s):
    if s == "":
        return None
    v = float(s)
    check(math.isfinite(v), "nonfinite")
    return v


def moment(x):
    n = len(x)
    return dict(n=n, bias=statistics.mean(x) if n else None,
                sd=statistics.stdev(x) if n > 1 else None,
                rmse=math.sqrt(math.fsum(v*v for v in x)/n) if n else None)


def identity(s):
    n = s["n"]
    if not n:
        return None
    return abs(s["rmse"]**2-s["bias"]**2-(n-1)/n*(s["sd"] or 0)**2)


def indexed(path, *fields):
    with path.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    data = {tuple(r[k] for k in fields): r for r in rows}
    check(len(data) == len(rows), "duplicate key")
    return data


def rebuild(folder, gate, targets):
    raw = indexed(folder / "repeat.csv", "stream", "b")
    summary = indexed(folder / "summary.csv", "stream", "kind")
    pairs = indexed(folder / "paired.csv", "stream") if gate["passed"] else {}
    check(len(raw) == 400 and len(summary) == 4 and len(pairs) == 2*gate["passed"], "counts")
    refs, measured, residuals, streams, reported = {}, {}, {}, {}, {}
    differences = []

    def compare(x, y, name):
        if x is None or y is None:
            check(x is y, name)
        else:
            differences.append(abs(x-y))
            check(abs(x-y) <= 1e-14, name)

    for i in ("0", "1"):
        err = {k: {} for k in METHODS}
        for b in range(200):
            row = raw[i, str(b)]
            ref = number(row["reference"])
            check(refs.setdefault(b, ref) == ref, "different references")
            for k in METHODS:
                value = number(row[k])
                reason = row[k+"_reason"]
                ran = gate["passed"] or k == METHODS[int(i)]
                expected = ("not_run" if not ran else "invalid_reference" if ref is None
                            else "nonfinite" if value is None else "")
                check(reason == expected and row[k+"_valid"] == str(int(not reason))
                      and (ran or value is None), "missing status")
                e = None if reason else value-ref
                compare(e, number(row[k+"_error"]), "error")
                if e is not None:
                    err[k][b] = e
        for k in METHODS:
            s = moment(list(err[k].values()))
            line = summary[i, k]
            orig = k == METHODS[int(i)]
            check(line["original"] == str(int(orig)) and line["total"] == "200", "flag")
            for m, v in s.items():
                compare(v, number(line[m]), m)
                target = targets[k]["n_defined" if m == "n" else m] if orig else None
                compare(target, number(line["target_" + ("n_defined" if m == "n" else m)]), m)
            residuals[i+"."+k] = identity(s)
            reported[i+"."+k] = identity({m: number(line[m]) for m in s})
            if orig:
                measured[k] = s
        if gate["passed"]:
            common = sorted(err["naive"].keys() & err["corrected"].keys())
            d = sorted(abs(err["corrected"][b])-abs(err["naive"][b]) for b in common)
            expected = dict(n=len(d), smaller=sum(x < -1e-12 for x in d),
                            ties=sum(abs(x) <= 1e-12 for x in d), larger=sum(x > 1e-12 for x in d))
            for pct in (10, 50, 90):
                t = (len(d)-1)*pct/100
                j = math.floor(t)
                v = d[j]+(t-j)*(d[math.ceil(t)]-d[j]) if d else None
                expected["median" if pct == 50 else f"p{pct}"] = v
            for k in METHODS:
                for m, v in moment([err[k][b] for b in common]).items():
                    if m != "n":
                        expected[k+"_"+m] = v
            for m in ("bias", "sd", "rmse"):
                x, y = expected["naive_"+m], expected["corrected_"+m]
                expected["delta_"+m] = None if x is None or y is None else y-x
            for m, v in expected.items():
                compare(v, number(pairs[i,][m]), m)
            streams[i] = expected
    r = moment([v for v in refs.values() if v is not None])
    measured["reference"] = dict(n=r["n"], mean=r["bias"], sd=r["sd"])
    ok = True
    for k, s in measured.items():
        check(gate["counts"][k] == s["n"], "n")
        ok &= s["n"] == 200
        for m, v in s.items():
            if m == "n":
                continue
            line = gate["comparisons"][k+"."+m]
            target = targets[k][m]
            diff = abs(v-target) if v is not None else None
            compare(v, line["actual"], m)
            compare(target, line["target"], m)
            compare(diff, line["abs_diff"], m)
            ok &= diff is not None and diff <= 1e-8
    check(gate["passed"] == ok and len(gate["comparisons"]) == 8
          and gate["tolerance"] == 1e-8, "primary gate")
    check(all(v is None or v <= 1e-14 for v in [*residuals.values(), *reported.values()]),
          "RMSE identity")
    return dict(primary=measured, paired=streams, identity_abs=residuals,
                summary_identity_abs=reported, max_abs_diff=max(differences, default=None))


if __name__ == "__main__":
    folder = Path(__file__).resolve().parents[1] / "reports/015"
    checks = json.loads((folder / "checks.json").read_bytes())
    for file, h in checks["csv_sha256"].items():
        check(hashlib.sha256((folder / file).read_bytes()).hexdigest() == h, file)
    result = rebuild(folder, checks["gate"], checks["inputs"]["targets"])
    print(json.dumps(result, indent=2, allow_nan=False))
