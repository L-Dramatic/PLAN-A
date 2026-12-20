"""验收所有预测后按键连接参考，导出公开标量。"""
import json
from pathlib import Path
import subprocess
import sys

from export018 import table
from freeze019 import (KEYS, LOCK, OUT, ROOT, appendix, audit, digest, frozen, prior_table,
                       require, validate)
from metrics019 import summarize
from run015 import save
from run019 import COMMON, STAGES, read_batch
from summarize019 import rebuild, verify


def join(records, p):
    rows = []
    for method, tag in (("S", "017"), ("T", "016")):
        ref = "R_"+method
        old = prior_table(tag, [ref])
        require(all(old[0, b][ref] == old[1, b][ref] for b in range(200)), "ref mismatch")
        for r in (5, 20):
            stage = method+str(r)
            for key in KEYS:
                data = records[stage][key]
                row = dict(method=method, r=r, stream=key[0], b=key[1],
                           **{k: data[k] for k in COMMON}, R=float(old[key][ref]),
                           P=p[key] if stage == "S5" else None, Z=data.get("Z"))
                needed = "N K U theta rho F lambda u C A V D W R".split()
                if stage == "S5":
                    needed += ["P", "Z"]
                missing = [k for k in needed if row[k] is None]
                rows.append(dict(**row, valid=int(not missing), reason=",".join(missing)))
    return rows


def write_tables(out, rows):
    stats, paths, groups, leaves, decision = summarize(rows)
    require(all(x["total"] != 1 for x in groups), "singleton")
    out.mkdir(exist_ok=True, parents=True)
    files = {}
    for name, data in zip(("repeat", "summary", "paths", "groups", "leave_one"),
                          (rows, stats, paths, groups, leaves), strict=True):
        path = out / (name+".csv")
        table(path, data)
        files[path.name] = digest(path)
    return files, decision


def export(out):
    lock, plans = frozen()
    binding = digest(LOCK)
    records, p, receipt = read_batch(plans, binding, True)
    require(receipt == json.loads((OUT/"verified.json").read_bytes()), "receipt")
    rows = join(records, p)
    files, decision = write_tables(out, rows)
    result = rebuild(out)
    require(result["decision"] == decision, "decision")
    tests = subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "tools",
                            "-p", "test_*019.py", "-v"], cwd=ROOT, capture_output=True,
                           encoding="utf8", check=True)
    passed = [x.split()[0] for x in tests.stderr.splitlines() if x.endswith(" ... ok")]
    require(passed and f"Ran {len(passed)} tests" in tests.stderr, "tests")
    times = json.loads((OUT/"times.json").read_bytes())
    counts = {k: len(list((OUT/"scalars").glob(k+"_*.json"))) for k in (*STAGES, "P")}
    require(times.keys() == counts.keys() and set(counts.values()) == {400}, "budget")
    reads = {"S5": 200000, "S20": 800000, "T5": 0, "T20": 800000, "P": 600000}
    cost = dict(stages=times, checkpoint_counts=counts, new_reads=reads,
                new_total=sum(reads.values()), shared_Y_once=sum(reads.values())-reads["T20"],
                reused_T5=200000, reused_R_per_method=1200000)
    fields = "floor clip fallback invalid_q zero_g zero_v den_tiny den_nonpos z_nan z_inf".split()
    anomalies = {stage: {k: sum(x[k] for x in items.values()) for k in fields}
                 for stage, items in records.items()}
    save(out/"checks.json", dict(frozen=lock, lock_sha256=binding, tests=passed,
         inputs=json.loads((OUT/"banks.json").read_bytes()), receipt=receipt, cost=cost,
         scripts={p.name: digest(p) for p in (ROOT/"tools").glob("*019.py")},
         csv_sha256=files, public_rebuild=result, historical_audit=audit(plans, validate()),
         exploratory018=appendix(), anomalies=anomalies, invalid_rows=sum(1-x["valid"] for x in rows)))
    print(verify(out))


if __name__ == "__main__":
    export(Path(sys.argv[1]) if len(sys.argv) > 1 else OUT/"public")
