"""从本地单点结果导出标量表，附上独立重建及测试记录。"""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from inputs015 import B, KINDS, ROOT, digest, require
from run015 import OUT, METRICS, errors, save, seal, stats
from summarize015 import rebuild


def table(out, name, rows):
    with (out / name).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def paired(a, c):
    common = [(x, y) for x, y in zip(a, c, strict=True) if x is not None and y is not None]
    delta = np.asarray([abs(y)-abs(x) for x, y in common])
    q = np.quantile(delta, [.1, .5, .9]).tolist() if common else [None]*3
    row = dict(n=len(common), smaller=int(sum(delta < -1e-12)), larger=int(sum(delta > 1e-12)),
               ties=int(sum(abs(delta) <= 1e-12)), p10=q[0], median=q[1], p90=q[2])
    for j, k in enumerate(KINDS):
        s = stats([pair[j] for pair in common])
        row.update({k + "_" + m: s[m] for m in METRICS})
    for m in METRICS:
        x, y = row["naive_"+m], row["corrected_"+m]
        row["delta_"+m] = None if x is None or y is None else y-x
    return row


def export(out):
    out.mkdir(exist_ok=True, parents=True)
    data = json.loads((OUT / "results.json").read_bytes())
    meta, gate, refs = data["meta"], data["gate"], data["refs"]
    require(len(refs) == B and len(data["cells"]) == 2, "results")
    # 完成配对后才写入计数。断点绑定只包含计算前已知的输入信息。
    binding = seal({k: v for k, v in meta.items() if k != "paired_identical_draws"})

    def checkpoint(name, values):
        record = json.loads((OUT / (name + ".json")).read_bytes())
        require(record.pop("checksum") == seal(record) and record["name"] == name
                and record["binding"] == binding and record["values"] == values
                and len(record["inputs"]) == B, name)
        return record["inputs"]

    checkpoint("reference", refs)
    require(gate == json.loads((OUT / "primary.json").read_bytes()), "primary")
    repeat, summary, pairs = [], [], []
    for i, cells in enumerate(data["cells"]):
        ids = [checkpoint(f"{i}_{k}", values) for k, values in cells.items()]
        require(ids[0] == ids[-1], "unpaired checkpoints")
        err = {}
        for k in KINDS:
            original = k == KINDS[i]
            require((k in cells) == (original or gate["passed"]), "stage")
            target = meta["targets"][k] if original else {}
            err[k] = errors(cells.get(k, [None]*B), refs)
            s = stats(err[k])
            summary.append(dict(stream=i, kind=k, original=int(original), total=B,
                                **s, **{"target_"+m: target.get(m) for m in ("n_defined", *METRICS)}))
        for b, ref in enumerate(refs):
            row = dict(stream=i, b=b, reference=ref)
            for k in KINDS:
                v = cells[k][b] if k in cells else None
                reason = ("not_run" if k not in cells else "invalid_reference" if ref is None
                          else "nonfinite" if v is None else "")
                row.update({k: v, k+"_error": err[k][b], k+"_valid": int(not reason),
                            k+"_reason": reason})
            repeat.append(row)
        if gate["passed"]:
            pairs.append(dict(stream=i, **paired(err["naive"], err["corrected"])))
    table(out, "repeat.csv", repeat)
    table(out, "summary.csv", summary)
    files = ["repeat.csv", "summary.csv"]
    if pairs:
        table(out, "paired.csv", pairs)
        files.append("paired.csv")
    scripts = {p.name: digest(p) for p in (ROOT / "tools").glob("*015.py")}
    require(meta["driver"].items() <= scripts.items(), "changed driver")
    tests = subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "tools",
                            "-p", "test_*015.py", "-v"], cwd=ROOT, capture_output=True,
                           encoding="utf8", check=True)
    print(tests.stderr)
    passed = [line.split()[0] for line in tests.stderr.splitlines() if line.endswith(" ... ok")]
    require(passed and f"Ran {len(passed)} tests" in tests.stderr, "test count")
    audit = rebuild(out, gate, meta["targets"])
    task = ROOT / "reports/015/TASK.md"
    task = task if task.exists() else ROOT / "CODEX_NEXT.md"
    require(digest(task) == "2d854bbdeb0ed8f7fff6b1cc6b7fddbcf5dd6ee5b6c95f9ba1ae797fcabc2608",
            "task changed")
    save(out / "checks.json", dict(inputs=meta, gate=gate, public_rebuild=audit,
         task_sha256=digest(task), scripts=scripts, tests=passed,
         budget=dict(new_training=0, attribution_recalculations=0, cached_per_estimate=500),
         csv_sha256={f: digest(out / f) for f in files}))


if __name__ == "__main__":
    export(Path(sys.argv[1]) if len(sys.argv) > 1 else OUT / "public")
