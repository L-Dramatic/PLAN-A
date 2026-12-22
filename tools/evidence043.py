"""043 公开证据索引。只依赖 Python 标准库和 --list-inputs 中的公开文件。"""

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
from collections import Counter
from functools import cache
from pathlib import Path
from statistics import fmean as avg, stdev, pvariance

TABLES = {
    39: "repeat_cifar10_P summary forecast",
    40: "moment_cifar10_P summary",
    41: "repeat_cifar10_P summary predictions crossings mechanism signs decision forecast mae",
    42: "repeat summary signs leave_one mechanism full calibration forecast endpoints",
}
FILES = [
    f"{r:03}/{name}"
    for r, t in TABLES.items()
    for name in ["TASK.md", "checks.json", *(s + ".csv" for s in t.split())]
]
B = range(512)
K = (64, 128, 160, 192, 224, 256, 384, 512, 1024, 2000)
ENDS = (64, 2000)
PAIR = "逐重复重建"
AGG = "从公开汇总重新计算"
TRACE = "仅追溯来源"
SECOND = "prespecified_secondary"
CP = ("cifar10", "P")
NA = "NA"
index = []
coverage = {}
errors = []
diffs = []
hashes = {}
docs = {}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def hashfile(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(x, y, label):
    if isinstance(y, float):
        d = abs(float(x) - y)
        require(math.isfinite(d) and d <= 1e-11 + 1e-9 * abs(float(x)), f"{label}: {x} != {y}")
        diffs.append(d)
    else:
        require(str(x) == str(y), f"{label}: {x} != {y}")


def unique(values, label):
    it = iter(values)
    val = next(it, None)
    require(val is not None and next(it, None) is None, "missing or duplicate " + label)
    return val


def stream(name):
    with (root / name).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        require(len(set(reader.fieldnames)) == len(reader.fieldnames), name + " header")
        for t in reader:
            require(None not in t and None not in t.values(), name + " width")
            yield t


@cache
def table(name):
    return list(stream(name))


def one(r, file, **keys):
    name = f"{r:03}/{file}.csv"
    sel = ";".join(f"{k}={v}" for k, v in keys.items())
    row = unique((t for t in table(name) if all(t[k] == str(v) for k, v in keys.items())), name + " " + sel)
    return row, name, sel


def load_doc(r):
    doc = json.loads((root / f"{r:03}/checks.json").read_bytes())
    z = doc["frozen"]
    lock = hashlib.sha256((json.dumps(z, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()).hexdigest()
    check(doc.get("lock_sha256", doc.get("lock")), lock, "frozen")
    check(hashes[f"{r:03}/TASK.md"], z.get("task") or z["inputs"]["CODEX_NEXT.md"], "task")
    return doc


def stats(a):
    mean = avg(a)
    se = stdev(a) / math.sqrt(len(a))
    return dict(
        n=len(a),
        delta=mean,
        se=se,
        lo=mean - 3 * se,
        hi=mean + 3 * se,
        neg=sum(v < 0 for v in a),
        pos=sum(v > 0 for v in a),
        tie=a.count(0),
    )


def verdict(a, b):
    if a["hi"] < 0 < b["lo"]:
        return "confirm"
    if a["lo"] > 0 or b["hi"] < 0:
        return "refute"
    return "insufficient"


def sub(a, b):
    return [x - y for x, y in zip(a, b, strict=True)]


def agree(row, v):
    for n, x in v.items():
        names = {
            "lo": ["lo", "lower"],
            "hi": ["hi", "upper"],
            "neg": ["neg", "negative"],
            "pos": ["pos", "positive"],
            "tie": ["tie", "ties"],
            "se": ["se", "mcse"],
        }
        col = next(k for k in names.get(n, [n]) if k in row)
        check(row[col], x, col)


def put(meta, source, metric, original, value, formula, unit="MSE", st=None, n=512):
    claim, r, role, level, bank, attr, m, k, rule, contrast = meta
    start = len(diffs)
    check(original, value, metric)
    if st and source[0]:
        agree(source[0], st)
    numeric = isinstance(value, (float, int)) and not isinstance(value, bool)
    index.append(
        dict(
            claim_id=claim,
            round=f"{r:03}",
            role=role,
            level=level,
            bank=bank,
            attr=attr,
            reference={39: "H0", 40: "Hout", 41: "Hout", 42: "Hseed"}[r],
            m=m,
            k=k,
            rule=rule,
            contrast=contrast,
            metric=metric,
            unit=unit,
            n=st["n"] if st else n,
            source_value=original,
            rebuilt=value,
            difference=float(value) - float(original) if numeric else NA,
            mcse=st["se"] if st else NA,
            lo=st["lo"] if st else NA,
            hi=st["hi"] if st else NA,
            neg=st["neg"] if st else NA,
            pos=st["pos"] if st else NA,
            tie=st["tie"] if st else NA,
            direction=("negative" if st["hi"] < 0 else "positive" if st["lo"] > 0 else "uncertain") if st else NA,
            status="PASS",
            source=source[1],
            filter=source[2],
            formula=formula,
            max_field_error=max(diffs[start:], default=0),
        )
    )


def context(claim, r, m, k, contrast, role=SECOND, rule="Orig", case=CP, level=PAIR):
    return (claim, r, role, level, *(("cifar10", "EK-FAC30") if r == 42 else case), m, k, rule, contrast)


def risk(meta, src, left, right, formula):
    row = src[0]
    s = stats(sub(left, right))
    r = meta[1]
    a, b = math.sqrt(avg(left)), math.sqrt(avg(right))
    require(a > 0 and b > 0, "RMSE denominator")
    put(meta, src, "delta", row["delta"], s["delta"], formula, st=s)
    for key, val in zip(("rmse3", "rmse2") if r == 42 else ("rmse_left", "rmse_right"), (a, b)):
        put(meta, src, key, row[key], val, "sqrt(mean(loss))", "LDS")
    reverse = meta[0] == "E3" and meta[-1] == "B-A"
    field = (
        ("right_vs_left_pct" if reverse else "left_vs_right_pct")
        if r == 41
        else "pct" if r == 42 else "change_pct"
    )
    put(
        meta,
        src,
        field,
        row[field],
        100 * ((b / a if reverse else a / b) - 1),
        "100*(A/B-1)" if reverse else "100*(left/right-1)",
        "%",
    )
    if r <= 40:
        check(row["sign"], "positive" if s["lo"] > 0 else "negative" if s["hi"] < 0 else "uncertain", "sign")
    return s


def joint(meta, a, b, keys):
    for u in (-1, 0, 1):
        for v in (-1, 0, 1):
            src = one(meta[1], "signs", **keys, small=u, full=v)

            def sg(x):
                return int(x > 0) - int(x < 0)

            count = sum((sg(x), sg(y)) == (u, v) for x, y in zip(a, b, strict=True))
            put(meta, src, f"sign({u},{v})", src[0]["count"], count, "count(sign64,sign2000)", "b")


def keycheck(t, key, d, ok):
    require(ok and key not in d, f"illegal or duplicate key {key}")
    if "groups" in t:
        check(t["groups"], 1 if int(t["k"]) == 2000 else 64, "groups")


def loss(t, rule):
    l, e, h, a = [float(t[n]) for n in ("loss_" + rule, "err_" + rule, "H", rule)]
    require(
        all(map(math.isfinite, (l, e, h, a)))
        and max(abs(h), abs(a)) <= 1 + 1e-11
        and 0 <= l <= 4 + 1e-11
        and e * e <= l + 1e-11,
        "invalid loss",
    )
    check(e, a - h, "mean error")
    if int(t["groups"]) == 1:
        check(l, e * e, "full loss")
    return l, e


def parts(l, e, k):
    v = (l - e * e) * 64 / 63 if k != 2000 else 0.0
    return l, v, l - v, e


def mechanism(meta, src, x, y):
    a = avg(x)
    b = avg(y)
    s = stats(sub(x, y))
    t = src[0]
    if "r2" in t:
        agree(t, dict(r2=b, r3=a))
    put(
        meta, src, "delta_" + t["term"], t["delta"], s["delta"], "Vq=64/63*(loss-err^2) or 0 at Q; C=loss-Vq", st=s
    )
    return s["delta"]


def root_trace(claim, r, m):
    filters = dict(bank="cifar10", attr="P", k=64)
    if r == 39:
        filters.update(m=m, score="Orig")
    src = one(r, "forecast" if r == 39 else "predictions", **filters)
    z = unique(
        (t for t in docs[r]["frozen"]["forecast"] if all(str(t[k]) == str(x) for k, x in filters.items())), "root"
    )
    meta = context(claim, r, m, NA, "3-2", "forecast", level=TRACE)
    put(
        meta,
        src,
        "frozen_root",
        src[0]["root"],
        z["root"],
        "root vs checks.json frozen.forecast; no fit",
        "queries",
        n=1,
    )


def e1():
    old = docs[39]
    require(
        docs[40]["frozen"]["prior"] == [old[n] for n in ("lock_sha256", "candidate_sha256", "reference_sha256")],
        "039 receipts",
    )
    K0 = set(K) - {160, 224}
    units = (24, 25)
    base, moved, refs = {}, {}, {}
    for r, d in ((39, base), (40, moved)):
        for t in stream("039/repeat_cifar10_P.csv" if r == 39 else "040/moment_cifar10_P.csv"):
            if t["m"] != "64":
                continue
            u, b, k = map(int, (t["unit"], t["b"], t["k"]))
            rep = int(t["r"]) if r == 39 else 0
            key = (u, b, k, rep)
            keycheck(
                t,
                key,
                d,
                (t["bank"], t["attr"]) == CP and u in units and b in B and k in K0 and (r == 40 or rep in (2, 3)),
            )
            if r == 39:
                d[key] = loss(t, "Orig")
                require(refs.setdefault(key[:3], t["H"]) == t["H"], "039 H")
            else:
                z, w = float(t["out"]), float(t["out2"])
                require(w >= 0 and z * z <= w + 1e-11, "040 shift")
                d[key] = t
                for j in (2, 3):
                    l, e = base[u, b, k, j]
                    a = l - 2 * float(t["out_Orig" + str(j)]) + w
                    require(0 <= a <= 4 and (e - z) ** 2 <= a + 1e-11, "040 loss")
                    if k == 2000:
                        check(a, (e - z) ** 2, "040 full")
                    t[j] = a
    require(len(base) == 16384 and len(moved) == 8192 and len(refs) == 8192, "039/040 missing keys")
    coverage.update(old64=len(base), moments64=len(moved))
    for r, grid in ((39, ENDS), (40, (64, 192, 256, 384, 2000))):
        result = {}
        for k in grid:

            def vals(j):
                return [avg(base[u, b, k, j][0] if r == 39 else moved[u, b, k, 0][j] for u in units) for b in B]

            spec = dict(unit="all", score="Orig") if r == 39 else dict(H="Hout", left="Orig3", right="Orig2")
            src = one(r, "summary", bank="cifar10", attr="P", m=64, k=k, **spec)
            meta = context("E1", r, 64, k, "3-2", "primary" if k in ENDS else SECOND)
            result[k] = risk(
                meta,
                src,
                vals(3),
                vals(2),
                "039 loss_Orig" if r == 39 else "039 loss_Orig - 2*040 out_Orig{r} + out2",
            )
        check(docs[r]["primary"]["decision"], verdict(result[64], result[2000]), "E1 gate")
    root_trace("E1", 39, 64)


def read41():
    d, h = {}, {}
    for t in stream("041/repeat_cifar10_P.csv"):
        u, b, k = map(int, (t["unit"], t["b"], t["k"]))
        c = t["config"]
        key = (u, b, k, c)
        keycheck(
            t, key, d, (t["bank"], t["attr"]) == CP and u in (26, 27) and b in B and k in K and c in tuple("OABCF")
        )
        require(h.setdefault(key[:3], t["H"]) == t["H"], "041 common H")
        d[key] = parts(*loss(t, "Orig"), k)
    require(len(d) == 51200 and len(h) == 10240, "041 missing keys")
    coverage.update(repeat41=len(d), H41=len(h))
    return d


def sum41(case, pair, k, name="summary", **kw):
    return one(41, name, bank=case[0], attr=case[1], left=pair[0] + "Orig", right=pair[1] + "Orig", k=k, **kw)


def e23(d):
    results = {}

    def vals(c, k, j=0):
        return [avg(d[u, b, k, c][j] for u in (26, 27)) for b in B]

    for pair in ("CA", "BA", "BO", "AO"):
        main = pair == "BA"
        for k in K if pair == "CA" else ENDS:
            m = {"CA": "48", "BA": "32/48", "BO": "32", "AO": "48/32"}[pair]
            meta = context("E2" if pair == "CA" else "E3", 41, m, k, "-".join(pair), "primary" if main else SECOND)
            src = sum41(CP, pair, k)
            x, y = pair
            s = risk(
                meta, src, vals(x, k), vals(y, k), "mean_u(loss_Orig left-right); O=32x2 A=48x2 B=32x3 C=48x3"
            )
            results[pair, k] = s
            if pair == "CA" and k in ENDS:
                terms = [
                    mechanism(meta, sum41(CP, pair, k, "mechanism", term=term), vals(x, k, j), vals(y, k, j))
                    for j, term in ((1, "Vq"), (2, "C"))
                ]
                check(s["delta"], sum(terms), "041 Vq+C")
    for k in ENDS:
        for b in B:
            for u in (26, 27):
                a, w, o = (d[u, b, k, c][0] for c in "ABO")
                check(w - a, (w - o) - (a - o), "budget identity")
    joint(
        context("E3", 41, "32/48", "64,2000", "B-A", "primary"),
        *(sub(vals("B", k), vals("A", k)) for k in ENDS),
        dict(bank="cifar10", attr="P", left="BOrig", right="AOrig"),
    )
    root_trace("E2", 41, 48)
    z = one(41, "crossings", bank="cifar10", attr="P", left="COrig", right="AOrig")
    series = {k: results["CA", k] for k in K}
    last = max(k for k in K if series[k]["hi"] < 0)
    first = min(k for k in K if k > last and series[k]["lo"] > 0)
    crosses = "|".join(f"{a}-{b}" for a, b in zip(K, K[1:]) if series[a]["delta"] * series[b]["delta"] < 0) or NA
    for n, v in (("intervals", crosses), ("last_negative", last), ("next_positive", first)):
        put(
            context("E2", 41, 48, "grid", "C-A"),
            z,
            n,
            z[0][n],
            v,
            "grid sign / strict interval",
            "queries",
            n=len(K),
        )
    t = one(41, "decision", bank="cifar10", attr="P", rule="Orig")[0]
    check(t["CA"], verdict(series[64], series[2000]), "CA")
    a, b = (results["BA", k] for k in ENDS)
    check(
        t["BA"],
        "confirm" if min(a["lo"], b["lo"]) > 0 else "refute" if min(a["hi"], b["hi"]) < 0 else "insufficient",
        "BA",
    )


def e4():
    for bank, attr in [CP, ("cifar10", "E"), ("qnli", "P"), ("qnli", "Tn")]:
        case = bank, attr
        keys = dict(bank=bank, attr=attr)
        if case != CP:
            ends = []
            for k in ENDS:
                src = sum41(case, "CA", k)
                t = src[0]
                delta = float(t["rmse_left"]) ** 2 - float(t["rmse_right"]) ** 2
                se = float(t["se"])
                s = dict(
                    n=512,
                    delta=delta,
                    se=se,
                    lo=delta - 3 * se,
                    hi=delta + 3 * se,
                    **{key: int(t[key]) for key in ("neg", "pos", "tie")},
                )
                require(se >= 0 and s["neg"] + s["pos"] + s["tie"] == 512, "summary counts")
                put(
                    context("E4", 41, 48, k, "C-A", "control", case=case, level=AGG),
                    src,
                    "delta",
                    t["delta"],
                    delta,
                    "rmse_left^2-rmse_right^2; published se and counts",
                    st=s,
                )
                ends.append(s)
            check(one(41, "decision", **keys, rule="Orig")[0]["CA"], verdict(*ends), "CA transfer")
        for model in ("main", "Orig_direct"):
            residuals = []
            matches = 0
            for k in K[:-1]:
                p = float(one(41, "predictions", **keys, k=k)[0][model])
                frozen = unique(
                    (
                        v
                        for v in docs[41]["frozen"]["forecast"]
                        if (v["bank"], v["attr"], v["k"]) == (bank, attr, k)
                    ),
                    "forecast",
                )
                check(frozen[model], p, "prediction")
                a = float(sum41(case, "CA", k)[0]["delta"])
                t = sum41(case, "CA", k, "forecast", model=model)[0]
                match = int(p * a > 0)
                agree(t, dict(forecast=p, actual=a, delta=a - p, match=match))
                residuals.append(abs(a - p))
                matches += match
            src = one(41, "mae", **keys, model=model, part="small")
            agree(src[0], dict(n=len(residuals), matches=matches))
            put(
                context("E4", 41, 48, "small", "C-A", "forecast", case=case, level=AGG),
                src,
                "mae_" + model,
                src[0]["mae"],
                avg(residuals),
                "mean(abs(actual-forecast))",
                "MSE",
                n=len(residuals),
            )
    coverage.update(forecast41_small=72)


def read42():
    d, h = {}, {}
    for t in stream("042/repeat.csv"):
        b, m, r, k = key = tuple(int(t[j]) for j in ("b", "m", "r", "k"))
        keycheck(t, key, d, b in B and m in (50, 200) and r in (2, 3) and k in ENDS)
        require(h.setdefault((b, k), t["H"]) == t["H"], "042 common H")
        d[key] = {q: parts(*loss(t, q), k) for q in ("Orig", "Plug")}
        for q, (l, v, c, e) in d[key].items():
            a = float(t["abs_" + q])
            require(abs(e) <= a + 1e-11 and a * a <= l + 1e-11, "042 absolute error")
    require(len(d) == 4096 and len(h) == 1024, "042 missing keys")
    coverage.update(repeat42=len(d), H42=len(h))
    return d


def vals(m, k, q, r, j=0):
    return [data[b, m, r, k][q][j] for b in B]


def delta(m, k, q="Orig"):
    return sub(vals(m, k, q, 3), vals(m, k, q, 2))


def e5():
    gates = docs[42]["decisions"]
    for m in (50, 200):
        ends = []
        for k in ENDS:
            meta = context("E5", 42, m, k, "3-2", "primary" if m == 50 else "control")
            src = one(42, "summary", m=m, k=k, rule="Orig")
            ends.append(risk(meta, src, vals(m, k, "Orig", 3), vals(m, k, "Orig", 2), "loss_Orig3-loss_Orig2"))
        if m == 50:
            main = verdict(*ends)
            check(gates["primary"], main, "042 primary")
        else:
            check(gates["control"], max(s["hi"] for s in ends) < 0, "042 control")
    a, b = [delta(50, k) for k in ENDS]
    joint(context("E5", 42, 50, "64,2000", "3-2", "primary"), a, b, dict(m=50, rule="Orig"))
    changes = 0
    for block in range(32):
        ends = [stats([v for i, v in enumerate(x) if i // 16 != block]) for x in (a, b)]
        state = verdict(*ends)
        changes += state != main
        for k, s in zip(ENDS, ends):
            src = one(42, "leave_one", block=block, k=k)
            check(src[0]["decision"], state, "leave_one")
            put(
                context("E5", 42, 50, k, "3-2"),
                src,
                "drop_" + str(block),
                src[0]["delta"],
                s["delta"],
                "omit b//16=block at both endpoints",
                st=s,
            )
    check(gates["changed"], changes, "changed")
    coverage.update(synchronous_blocks=32, changed=changes)


def e6():
    for m in (50, 200):
        for k in ENDS:
            s = {}
            for q in ("Orig", "Plug"):
                meta = context("E6", 42, m, k, "3-2", SECOND if m == 50 else "control", q)
                src = one(42, "summary", m=m, k=k, rule=q)
                s[q] = risk(meta, src, vals(m, k, q, 3), vals(m, k, q, 2), "loss3-loss2")
                terms = [
                    mechanism(
                        meta,
                        one(42, "mechanism", m=m, k=k, rule=q, term=term),
                        vals(m, k, q, 3, j),
                        vals(m, k, q, 2, j),
                    )
                    for j, term in ((1, "Vq"), (2, "C"))
                ]
                check(s[q]["delta"], sum(terms), "042 Vq+C")
                if k == 2000 and m == 50:
                    for r in (2, 3):
                        e = vals(m, k, q, r, 3)
                        check(avg(vals(m, k, q, r)), avg(e) ** 2 + pvariance(e), "offset+variance")
                        for term, value in (
                            ("mean", avg(e)),
                            ("squared", avg(e) ** 2),
                            ("variance", pvariance(e)),
                        ):
                            src = one(42, "full", m=m, rule=q, term=term)
                            put(
                                context("E6", 42, m, k, f"r={r}", SECOND, q),
                                src,
                                term,
                                src[0][f"r{r}"],
                                value,
                                "mean(err), mean(err)^2 or var(err,ddof=0)",
                                "LDS" if term == "mean" else "MSE",
                            )
            p = {}
            for r in (2, 3):
                p[f"P{r}"] = sub(vals(m, k, "Plug", r), vals(m, k, "Orig", r))
            p["J"] = sub(delta(m, k), delta(m, k, "Plug"))
            for x, y in zip(p["J"], sub(p["P2"], p["P3"]), strict=True):
                check(x, y, "J")
            for term, v in p.items():
                src = one(42, "calibration", m=m, k=k, term=term)
                s[term] = stats(v)
                meta = context(
                    "E6",
                    42,
                    m,
                    k,
                    term,
                    SECOND if m == 50 else "control",
                    "Orig-Plug" if term == "J" else "Plug-Orig",
                )
                put(
                    meta,
                    src,
                    term,
                    src[0]["delta"],
                    avg(v),
                    "dOrig-dPlug=P2-P3" if term == "J" else "loss_Plug,r-loss_Orig,r",
                    st=s[term],
                )
            gate = unique(
                (t for t in docs[42]["decisions"]["calibration"] if (t["m"], t["k"]) == (m, k)), "calibration"
            )
            agree(
                gate, dict(both=s["J"]["lo"] > 0 > s["P3"]["hi"], reversal=s["Orig"]["lo"] > 0 > s["Plug"]["hi"])
            )
            if (m, k) == (50, 2000):
                a, b = [float(one(42, "summary", m=m, k=k, rule=q)[0]["rmse3"]) for q in ("Plug", "Orig")]
                v = math.sqrt(avg(vals(m, k, "Plug", 3)) / avg(vals(m, k, "Orig", 3)))
                put(
                    context("E6", 42, m, k, "r=3", SECOND, "Plug/Orig"),
                    ({}, "042/summary.csv", "m=50;k=2000;rule=Plug,Orig"),
                    "fixed_pct",
                    100 * (a / b - 1),
                    100 * (v - 1),
                    "100*(rmse3_Plug/rmse3_Orig-1)",
                    "%",
                )


def e7():
    z = docs[42]["frozen"]
    t, u = [float(sum41(("cifar10", "E"), "CA", k)[0]["delta"]) for k in ENDS]
    for m in (50, 200):
        a = {}
        for r in (2, 3):
            a[r] = unique((x for x in z["anchors"] if x["m"] == m and x["r"] == r), "anchor")["values"][0]
            src = ({}, "042/checks.json", f"frozen.anchors;m={m};r={r}")
            known = unique(
                (t for t in docs[42]["known"]["metrics"] if (t["m"], t["r"], t["metric"]) == (m, r, "rmse")),
                "known",
            )
            put(
                context("E7", 42, m, 2000, f"r={r}", "known", level=TRACE),
                src,
                "anchor",
                a[r],
                known["known"],
                "values[0] vs known.metrics.rmse",
                "LDS",
                n=NA,
            )
        D = a[3] ** 2 - a[2] ** 2
        shift = 48 / m * (t - u)
        small, full = [delta(m, k) for k in ENDS]
        for target, pred, v in ((64, D + shift, small), (2000, D, full), ("64-2000", shift, sub(small, full))):
            if target in ENDS:
                p = unique((x for x in z["predictions"] if x["m"] == m and x["k"] == target), "frozen")
                check(p["pred"], pred, "pred")
            src = one(42, "forecast", m=m, target=target)
            meta = context("E7", 42, m, target, "3-2", "forecast")
            put(
                context("E7", 42, m, target, "3-2", "forecast", level=AGG),
                src,
                "prediction",
                src[0]["prediction"],
                pred,
                "D+48/m*T, D or 48/m*T; D=anchor3^2-anchor2^2; T=041 E CA64-CA2000",
                n=1,
            )
            put(meta, src, "actual", src[0]["actual"], avg(v), "mean(d) or mean(d64-d2000)")
            check(src[0]["abs_error"], abs(avg(v) - pred), "abs_error")
            s = stats([x - pred for x in v])
            put(meta, src, "residual", src[0]["delta"], s["delta"], "actual-prediction", st=s)


def x1():
    def meta(k, contrast):
        return context("X1", 42, 50, k, contrast, "posthoc", "Orig,Plug")

    a, b = [float(one(42, "full", m=50, rule=q, term="squared")[0]["r3"]) for q in ("Orig", "Plug")]
    den = -float(one(42, "calibration", m=50, k=2000, term="P3")[0]["delta"])
    x, y = [avg(vals(50, 2000, q, 3, 3)) ** 2 for q in ("Orig", "Plug")]
    d = avg(sub(vals(50, 2000, "Orig", 3), vals(50, 2000, "Plug", 3)))
    require(d > 0 and den > 0, "X1 denominator")
    put(
        meta(2000, "r=3"),
        ({}, "042/full.csv + 042/calibration.csv", "m=50;term=squared,r3;k=2000,term=P3"),
        "share",
        100 * (a - b) / den,
        100 * (x - y) / d,
        "100*(squared_Orig-squared_Plug)/(-P3)",
        "%",
    )
    w, z = [float(one(42, "endpoints", m=50, rule=q)[0]["delta"]) for q in ("Plug", "Orig")]
    s = stats(sub(*(sub(delta(50, 2000, q), delta(50, 64, q)) for q in ("Plug", "Orig"))))
    put(
        meta("2000-64", "3-2"),
        ({}, "042/endpoints.csv", "m=50;rule=Plug,Orig"),
        "interaction",
        w - z,
        s["delta"],
        "(d2000-d64)_Plug-(d2000-d64)_Orig",
        st=s,
    )


def run(ids, fn):
    try:
        return fn()
    except (ValueError, KeyError, StopIteration, ArithmeticError, TypeError, OSError) as e:
        status = "BLOCKED" if isinstance(e, OSError) else "MISMATCH"
        errors.append(
            dict(
                ids=ids,
                status=status,
                detail=type(e).__name__
                + " "
                + (Path(e.filename).name if isinstance(e, OSError) and e.filename else str(e)),
            )
        )
        if debug:
            raise


def main():
    global root, data, debug
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--list-inputs", action="store_true")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    if args.list_inputs:
        print(*FILES, sep="\n")
        return 0
    root = args.reports
    debug = args.debug
    if not args.out or args.out.exists():
        parser.error("specify a new --out directory")
    scope = {39: "E1", 40: "E1", 41: "E2 E3 E4 E7", 42: "E5 E6 E7 X1"}
    for name in FILES:
        hashes[name] = run(scope[int(name[:3])], lambda: hashfile(root / name))
    for r in TABLES:
        docs[r] = run(scope[r], lambda: load_doc(r))
    run("E1", e1)
    run("E2 E3", lambda: e23(read41()))
    run("E4", e4)
    data = run(scope[42], read42)
    if data:
        for name, fn in (("E5", e5), ("E6", e6), ("E7", e7), ("X1", x1)):
            run(name, fn)
    for name, digest in hashes.items():
        r = int(name[:3])
        if name.endswith(".csv") and docs[r] and digest:
            run(scope[r], lambda: check(docs[r]["files"][name[4:]], digest, name))
    counts = Counter(t["claim_id"] for t in index)
    status = {}
    for i in "E1 E2 E3 E4 E5 E6 E7 X1".split():
        issues = [e["status"] for e in errors if i in e["ids"].split()]
        status[i] = (
            "BLOCKED" if "BLOCKED" in issues or not counts[i] and not issues else "MISMATCH" if issues else "PASS"
        )
    for t in index:
        t["status"] = status[t["claim_id"]]
    args.out.mkdir(parents=True)
    if index:
        with (args.out / "summary.csv").open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(index[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(index)
    audit = dict(
        python=platform.python_version(),
        platform=platform.system(),
        script_sha256=hashfile(Path(__file__)),
        inputs_sha256=hashes,
        coverage=coverage,
        index_rows=counts,
        claims=status,
        errors=errors,
        missing=[n for n, h in hashes.items() if not h],
        float_checks=len(diffs),
        max_abs=max(diffs, default=None),
    )
    (args.out / "checks.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf8", newline="\n"
    )
    print(status, errors, counts, audit["max_abs"])
    return int(any(v != "PASS" for v in status.values()))


if __name__ == "__main__":
    sys.exit(main())
