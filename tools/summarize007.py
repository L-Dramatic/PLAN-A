"""从冻结输入用 CPU 重算第 007 轮。公开汇总之外的数组只写本地。"""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from capture002 import array_hash
from capture_dattri import check, digest
from freeze007 import inputs, write
from metrics007 import decision, evaluate_all, evaluate_arm
from summarize_001 import read
from swap import write_rows
from weights007 import controls, describe, placebo, pooled, q_distance


def main(out, frozen):
    start = perf_counter()
    lock, perm, _, data, kernels, original, h, q = inputs()
    check(lock == read(frozen / "lock.json") and np.array_equal(
        perm, np.load(frozen / "permutations.npy", allow_pickle=False)), "冻结记录变化")
    weights = {"Original": original, "Balanced": {}, "Out": {}}
    bins, controls_info = [], {}
    for g in "AB":
        bal, other, records, info = controls(q[g], h[g], original[g], collect=True)
        weights["Balanced"][g], weights["Out"][g] = bal, other
        bins.extend(dict(group=g, **r) for r in records)
        controls_info[g] = info
    both = int(np.logical_and.reduce([(a.any(0) & ~a.all(0)) for a in h.values()]).sum())
    fit = pooled(np.vstack([q[g] for g in "AB"]), np.vstack([h[g] for g in "AB"]))
    arms = {m: evaluate_arm(kernels, w, data) for m, w in weights.items()}
    rows, audit, local = evaluate_all(arms, data, h)
    print("基线、三种权重与逐种子复算完成", perf_counter()-start, flush=True)
    begin = perf_counter()
    draws = placebo(kernels, h, q, original, perm, data)
    print("99 次置换用时", perf_counter()-begin, flush=True)
    primary = next(r for r in rows if r["comparison"] == "primary" and r["scope"] == "all"
                   and r["method"] == "Balanced")
    null, wins = {}, {}
    for k in ("DQ", "T"):
        dist = np.array([z[k] for z in draws])
        value = primary[k]
        wins[k] = int((dist > value).sum())
        null[k] = dict(describe(dist), wins=wins[k], ties=int((dist == value).sum()))
    for m, w in weights.items():
        audit[m].update(q=q_distance(w), weights_sha256={g: array_hash(w[g]) for g in "AB"})
    for g in "AB":
        for s, k in kernels[g].items():
            check(array_hash(k) == lock["kernels"][f"{g}{s}"]["k_sha256"], "K 被修改")
    gate = decision(rows, wins)
    out.mkdir(parents=True, exist_ok=False)
    public = out / "public"
    public.mkdir()
    np.savez_compressed(out / "metrics.npz", **local)
    for name, records in (("summary", rows), ("membership", bins), ("placebo", draws)):
        write_rows(public / (name + ".csv"), records)
    result = dict(frozen=lock, lock_sha256=digest(frozen / "lock.json"), controls=controls_info,
                  both_supported=both, pooled=fit, metrics=audit, placebo=null, decision=gate,
                  constant_truth=int((np.ptp(data["truth"], axis=0)==0).sum()),
                  csv_sha256={p.name: digest(p) for p in public.glob("*.csv")},
                  script_sha256={p.name: digest(p) for p in Path("tools").glob("*007.py")})
    write(public / "checks.json", result)
    print(gate, perf_counter()-start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, default=Path("runs/frozen007"))
    cfg = parser.parse_args()
    main(cfg.out, cfg.frozen)
