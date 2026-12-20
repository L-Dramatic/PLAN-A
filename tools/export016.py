"""只读 016 标量断点。公开各流判定、成对诊断和可独立复算的逐重复量。"""
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from freeze016 import K, LOCK, OUT, PIN, ROOT, TRAK, digest, frozen, require, verify
from run015 import save
from run016 import checkpoint
from summarize016 import rebuild


def decision(n, a, b, d):
    if n != 200 or not np.isfinite([a, b, d]).all():
        return "incomplete"
    return "retain" if a < b and a < d else "reject"


def rms(x):
    return float(np.sqrt(np.mean(x*x)))


def distribution(row, prefix, x):
    row[prefix+"_mean"] = float(x.mean())
    row[prefix+"_sd"] = float(x.std(ddof=1))
    for p, v in zip((10, 50, 90), np.percentile(x, [10, 50, 90])):
        row[prefix+"_p"+str(p)] = float(v)


def summarize(s, rows):
    require([r["b"] for r in rows] == list(range(200)) and
            all(r["stream"] == s and r["paired"] == 1 for r in rows), "pairing")
    n = sum(r["valid"] for r in rows)
    result = dict(stream=s, total=200, valid=n, decision="incomplete", A=None, B=None, D=None)
    if n != 200:
        return result
    def col(k):
        x = np.array([r[k] for r in rows], dtype=float)
        require(np.isfinite(x).all(), k)
        return x
    nt, ct, p, ref, swap, ne, ce = map(col, ("T_N", "T_C", "P", "R_T", "S", "E_N", "E_C"))
    gap = p-ct
    a, b, d = rms(gap), rms(ct-ref), rms(ct-nt)
    result.update(A=a, B=b, D=d, decision=decision(n, a, b, d),
                  ref_mean=ref.mean(), ref_sd=ref.std(ddof=1))
    for k, x in (("N", nt), ("C", ct), ("P", p)):
        err = x-ref
        result.update({k+"_bias": err.mean(), k+"_sd": err.std(ddof=1), k+"_rmse": rms(err)})
    result.update(gap_mean=gap.mean(), gap_sd=gap.std(ddof=1), abs_gap_p50=np.median(abs(gap)),
                  abs_gap_p90=np.quantile(abs(gap), .9), abs_gap_max=max(abs(gap)),
                  gap_positive=int(sum(gap > 0)), gap_negative=int(sum(gap < 0)),
                  gap_equal=int(sum(gap == 0)), P_closer=int(sum(abs(p-ref) < abs(ct-ref))),
                  P_farther=int(sum(abs(p-ref) > abs(ct-ref))),
                  cross_identity=max(abs((ct-ce)-(K*(nt-ne)+(ct-K*nt)-(ce-K*ne)))))
    x, y = ct-swap, swap-p
    result.update(swap_rms=rms(x), CS_mean=x.mean(), SP_mean=y.mean(),
                  CS_var=x.var(ddof=1), SP_var=y.var(ddof=1), CS_SP_cov=np.cov(x, y, ddof=1)[0, 1],
                  swap_identity=max(abs(ct-p-(x+y))))
    for method in ("E_", "T_"):
        def get(k):
            return col(method+k)
        for name in ("mean_a", "cov", "mean_l", "rho", "theta", "F"):
            result[method+name+"_mean"] = get(name).mean()
        for name in ("floor", "clip", "invalid_q", "fallback", "zero_g", "zero_v"):
            result[method+name+"_total"] = int(get(name).sum())
        for name in ("diff_N", "diff_C", "theta_diff", "query_diff"):
            result[method+name+"_max"] = max(get(name))
        if not get("fallback").any():
            for name in ("cov", "mean_l"):
                result[method+name+"_over_rho"] = np.mean(get(name)/get("rho"))
        distribution(result, method+"UN", get("U")-get("N"))
        distribution(result, method+"CU", get("C")-get("U"))
    return result


def table(out, name, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (out / name).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def export(out):
    old, plans, lock = frozen()
    verify(OUT / TRAK, PIN)
    binding = digest(LOCK)
    # 保留首次加载失败时的锁。只有方法元数据字符串从 trak 修正为 trak10。
    history = {}
    initial = OUT / "initial"
    if initial.exists():
        verify(initial / "lock.json", (initial / "lock.sha256").read_text(encoding="ascii"))
        first = json.loads((initial / "lock.json").read_bytes())
        driver = first["drivers"]["run016.py"]
        verify(initial / "run016.py", driver)
        first["drivers"]["run016.py"] = lock["drivers"]["run016.py"]
        require(first == json.loads(LOCK.read_bytes()), "freeze drift")
        require((initial / "run016.py").read_bytes().replace(b'"trak", 10', b'"trak10", 10')
                == (ROOT / "tools/run016.py").read_bytes(), "unexpected driver change")
        history.update(initial_lock_sha256=digest(initial / "lock.json"), initial_driver_sha256=driver)
    records = []
    def read(name, plan):
        def absent():
            raise ValueError("missing "+name)
        record = checkpoint(name, binding, plan, absent)
        records.append(record)
        return record["value"]
    refs = [read(f"ref_{b}", plans[0][b, 1:21]) for b in range(200)]
    rows, summary = [], []
    for s, plan in enumerate(plans):
        batch = []
        for b, draw in enumerate(plan):
            r = read(f"{s}_{b}", draw)
            prev = old[200*s+b]
            require(r["R_T"] == refs[b] and r["E_check_N"] == float(prev["naive"])
                    and r["E_check_C"] == float(prev["corrected"]), "reference alignment")
            front = ("stream", "b", "valid", "reason", "paired", "R_T", "P", "S")
            batch.append({**{k: r[k] for k in front}, **r})
        summary.append(summarize(s, batch))
        rows.extend(batch)
    out.mkdir(exist_ok=True, parents=True)
    table(out, "repeat.csv", rows)
    table(out, "summary.csv", summary)
    audit = rebuild(out, lock)
    tests = subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "tools",
                            "-p", "test_*016.py", "-v"], cwd=ROOT, capture_output=True,
                           encoding="utf8", check=True)
    passed = [line.split()[0] for line in tests.stderr.splitlines() if line.endswith(" ... ok")]
    require(passed and f"Ran {len(passed)} tests" in tests.stderr, "tests")
    cost = {k: sum(r[k] for r in records) for k in ("seconds", "cpu_seconds")}
    save(out / "checks.json", dict(frozen=lock, lock_sha256=binding, tests=passed,
         **history,
         banks=json.loads((OUT / "banks.json").read_bytes()), verified_sha256=lock["expected"],
         scripts={p.name: digest(p) for p in (ROOT / "tools").glob("*016.py")},
         csv_sha256={f: digest(out / f) for f in ("repeat.csv", "summary.csv")},
         cost=dict(**cost, checkpoints=len(records), new_bytes=(OUT / TRAK).stat().st_size),
         public_rebuild=audit))
    print("verified", cost, audit["decision"], audit["max_abs_diff"])


if __name__ == "__main__":
    export(Path(sys.argv[1]) if len(sys.argv) > 1 else OUT / "public")
