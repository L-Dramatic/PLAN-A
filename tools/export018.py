"""从已核验的 018 预测断点导出。仅在确认整批预测哈希后才连接评分列。"""
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from freeze018 import (KEYS, LOCK, MAP, OUT, PRIOR, ROOT, appendix, digest, frozen,
                       historical, prior_table, require)
from metrics018 import joint, summarize
from run015 import save, seal
from run018 import STAGES, collect
from summarize018 import rebuild


def table(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def scoring(rows):
    require([(r["stream"], r["b"]) for r in rows] == KEYS, "checkpoint keys")
    cols = {name: [r[name] for r in rows] for name in
            ("W500_S", "W500_E", "W500_T", "D5000", "D4500")}
    cols["D5000_S"] = cols.pop("D5000")
    cols["D4500_S"] = cols.pop("D4500")
    for x, (tag, n, c, ref) in MAP.items():
        names = {"N_"+x: n, "C_"+x: c, "R_"+x: ref}
        if x == "S":
            names.update(Q5000_S="Q", W5000_S="W")
        old = prior_table(tag, names.values())
        require(all(old[0, j][ref] == old[1, j][ref] for j in range(200)), "ref mismatch")
        for name, field in names.items():
            cols[name] = [old[key][field] or None for key in KEYS]
    return {k: np.asarray(v, dtype=float).reshape(2, 200) for k, v in cols.items()}


def export(out):
    lock, plans = frozen()
    binding = digest(LOCK)
    receipt = json.loads((OUT / "verified.json").read_bytes())
    raw, audit = collect(OUT / "scalars", plans, binding)
    require(receipt == dict(lock=binding, rows_sha256=seal(raw), audit=audit, count=400), "receipt")
    cols = scoring(raw)
    lines, leaves = [], []
    for s in range(2):
        stats, omit = summarize(s, {k: v[s] for k, v in cols.items()})
        lines.extend(stats)
        leaves.extend(omit)
    out.mkdir(exist_ok=True, parents=True)
    table(out / "repeat.csv", raw)
    table(out / "summary.csv", lines)
    table(out / "leave_one.csv", leaves)
    check = rebuild(out)
    decision = joint([r["decision"] for r in lines if r["decision"] != "descriptive"])
    require(check["decision"] == decision, "decision")
    tests = subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "tools",
                            "-p", "test_*018.py", "-v"], cwd=ROOT, capture_output=True,
                           encoding="utf8", check=True)
    passed = [line.split()[0] for line in tests.stderr.splitlines() if line.endswith(" ... ok")]
    require(passed and f"Ran {len(passed)} tests" in tests.stderr, "tests")
    old = {r: json.loads((ROOT / "reports" / r / "checks.json").read_bytes()) for r in PRIOR}
    times = json.loads((OUT / "times.json").read_bytes())
    counts = {name: len(list((OUT / "scalars").glob(name+"_*.json"))) for name in STAGES}
    require(set(times) == set(STAGES) and set(counts.values()) == {400}, "counts")
    cost = dict(stages=times, checkpoint_counts=counts,
                reads=dict(W500=200000, D4500=1800000, D5000=2000000),
                reused_reference_per_method=1200000, reused_QW5000=2000000)
    save(out / "checks.json", dict(frozen=lock, lock_sha256=binding, tests=passed,
         inputs=json.loads((OUT / "banks.json").read_bytes()), receipt=receipt,
         scripts={p.name: digest(p) for p in (ROOT / "tools").glob("*018.py")},
         csv_sha256={f: digest(out / f) for f in ("repeat.csv", "summary.csv", "leave_one.csv")},
         cost=cost, public_rebuild=check, historical_audit=historical(plans, old),
         exploratory017=appendix(), anomalies={k: sum(r[k] for r in raw)
             for k in ("den_tiny", "den_nonpos", "z_nan", "z_inf")}))
    print(check)


if __name__ == "__main__":
    export(Path(sys.argv[1]) if len(sys.argv) > 1 else OUT / "public")
