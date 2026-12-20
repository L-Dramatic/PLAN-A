"""只读 017 断点，重建全部配对、资源账与独立核验。"""
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from freeze017 import (LOCK, OUT, PIN, ROOT, SOURCE, digest, frozen, parts, require,
                       sha, verify)
from metrics017 import CELLS, score_row, summary
from run015 import save, seal
from run017 import scalar
from summarize017 import rebuild


def table(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def history(lock):
    initial = OUT / "initial"
    if not initial.exists():
        return {}
    verify(initial / "lock.json", (initial / "lock.sha256").read_text(encoding="ascii"))
    first = json.loads((initial / "lock.json").read_bytes())
    script = first["scripts"]["freeze017.py"]
    verify(initial / "freeze017.py", script)
    first["scripts"]["freeze017.py"] = lock["scripts"]["freeze017.py"]
    require(first == lock, "changed rules")
    require((initial / "freeze017.py").read_bytes().replace(b"original_sha256=PLANS",
            b"original_sha256=list(PLANS)") == (ROOT / "tools/freeze017.py").read_bytes(),
            "unexpected freeze change")
    return dict(initial_lock_sha256=digest(initial / "lock.json"), initial_script_sha256=script)


def audit_plans(plans):
    """独立按附录 B 生成每行，并在 015 断点齐备时逐行对照原始输入指纹。"""
    keys = ["reference"] + [f"{s}_{kind}" for s in (0, 1) for kind in ("naive", "corrected")]
    paths = {k: ROOT / "runs/report015" / (k+".json") for k in keys}
    prior = {}
    if all(p.exists() for p in paths.values()):
        for k, p in paths.items():
            checkpoint = json.loads(p.read_bytes())
            require(checkpoint.pop("checksum") == seal(checkpoint) and checkpoint["name"] == k,
                    "015 checkpoint")
            prior[k] = checkpoint["inputs"]
    counts = dict(appendix_B=0, old_fingerprints=0, seed_partition=0, grid=0, reference=200)
    for s, a in enumerate(plans):
        rng = np.random.default_rng([0, 5, 100, s, 2, 7])
        for b, r in enumerate(a):
            p = np.random.default_rng([0, 7, b]).permutation(40)
            ref = np.sort(p[:20])
            masks = rng.choice(300, 100, replace=False)
            est = rng.choice(np.sort(p[20:]), 5, replace=False)
            gen = np.random.default_rng([17, s, b])
            cal = gen.permutation(np.setdiff1d(p[20:], est))
            order = gen.permutation(300)
            require(np.array_equal(r, np.r_[s, b, ref, masks, est, cal, order]), "appendix B")
            counts["appendix_B"] += 1
            require(len(set(ref) | set(est) | set(cal)) == 40, "seed union")
            counts["seed_partition"] += 1
            cells = np.concatenate([np.add.outer(g*300, h).ravel()
                                    for g in cal.reshape(3, 5) for h in order.reshape(3, 100)])
            require(np.unique(cells).size == 4500, "nine blocks")
            counts["grid"] += 1
            if prior:
                require(prior["reference"][b] == sha(r[1:22]) and
                        prior[f"{s}_naive"][b] == prior[f"{s}_corrected"][b] == sha(r[1:127]),
                        "015 inputs")
                counts["old_fingerprints"] += 1
    return counts


def collect(plans, binding):
    root = OUT / "scalars"
    require(len(list(root.glob("*.json"))) == 5400, "checkpoint count")
    refs = [scalar(root, [binding, sha(parts(row)[0])], f"ref_{b}")
            for b, row in enumerate(plans[0])]
    rows, stats = [], []
    for s, plan in enumerate(plans):
        batch = []
        for b, r in enumerate(plan):
            require(tuple(r[:2]) == (s, b), "keys")
            def read(key):
                return scalar(root, [binding, sha(r)], f"{s}_{b}_{key}")
            cal = {k: read(k) for k in ("L", *CELLS)}
            cal.update(read("noise"))
            est = {k: read(k) for k in ("N_S", "C_S")}
            batch.append(score_row(s, b, cal, est, refs[b]))
        stats.append(summary(s, batch))
        rows.extend(batch)
    return rows, stats


def export(out):
    lock, plans = frozen()
    verify(OUT / SOURCE, PIN)
    binding = digest(LOCK)
    rows, stats = collect(plans, binding)
    times = json.loads((OUT / "times.json").read_bytes())
    require({k: v["rows"] for k, v in times.items()} ==
            {"calibration": 400, "estimation": 400, "reference": 200}, "stage counts")
    out.mkdir(parents=True, exist_ok=True)
    table(out / "repeat.csv", rows)
    table(out / "summary.csv", stats)
    audit, _ = rebuild(out)
    tests = subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "tools",
                            "-p", "test_*017.py", "-v"], cwd=ROOT, capture_output=True,
                           encoding="utf8", check=True)
    passed = [line.split()[0] for line in tests.stderr.splitlines() if line.endswith(" ... ok")]
    require(passed and f"Ran {len(passed)} tests" in tests.stderr, "tests")
    cost = dict(stages=times, checkpoints=5400, new_bytes=(OUT / SOURCE).stat().st_size,
                cached_uses=dict(calibration=400*4500, estimation=400*500, reference=200*6000))
    save(out / "checks.json", dict(frozen=lock, lock_sha256=binding, **history(lock), tests=passed,
         banks=json.loads((OUT / "banks.json").read_bytes()), verified_sha256=lock["expected"],
         scripts={p.name: digest(p) for p in (ROOT / "tools").glob("*017.py")},
         csv_sha256={f: digest(out / f) for f in ("repeat.csv", "summary.csv")},
         cost=cost, public_rebuild=audit, coverage=audit_plans(plans)))
    print("verified", cost, audit)


if __name__ == "__main__":
    export(Path(sys.argv[1]) if len(sys.argv) > 1 else OUT / "public")
