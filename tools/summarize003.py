"""从第 003 轮采集目录离线复算。public 仅存汇总，逐例和逐组合保存在其外。"""
import argparse
from itertools import combinations
import json
from pathlib import Path
import time

import numpy as np
import scipy

from bind003 import bind
from capture002 import FIELDS, array_hash
from capture003 import RUNS, STAGES
from capture_dattri import check, digest
import coverage003
import mask003
from replay003 import alignment, compare, evaluate, panels, replay, running_mean
from summarize_001 import table
from swap import write_rows


def read_run(folder, binding, data):
    name = folder.name
    rec = json.loads((folder / "run.json").read_bytes())
    ref = binding["references"][name[0]]
    check(rec["name"] == name and rec["weights"] == ref["model_ids"]
          and rec["ensemble_id"] == list(range(10)) and rec["refs"] == ref["checkpoints_sha256"]
          and rec["inputs"] == binding["metadata_sha256"] and rec["dattri"] == binding["dattri_commit"]
          and rec["projection"] == dict(binding["projection"], proj_seed=RUNS[name][1])
          and rec["run_seed"] == rec["regularization"] == 0 and rec["device"] == "cuda"
          and rec["eval"] and rec["dtype"] == "float32" and rec["train_batches"] == 10
          and rec["train_batch"] == [500, 1, 28, 28] and rec["test_batches"] == 1
          and rec["test_batch"] == [299, 1, 28, 28] and tuple(rec["stages"]) == STAGES,
          "采集协议不一致 " + name)
    path = folder / "cache.npz"
    check(digest(path) == rec["cache_sha256"], "采集哈希 " + name)
    with np.load(path, allow_pickle=False) as f:
        for key in ("target_id", "train_id"):
            check(np.array_equal(f[key], data[key]), "缓存 ID 错位 " + key)
        z = dict(f)
    check(z["q"].shape == (10, 5000) and np.array_equal(running_mean(z["q"]), z["qbar"]),
          "训练 Q 聚合错误")
    for arm in ("OO", "OS"):
        k = z[arm + "_K"]
        f = z[arm + "_flags"]
        check(k.shape == (10, 299, 5000) and k.dtype == np.float32 and np.isfinite(k).all()
              and f.shape == (10, 299, len(STAGES)) and f.dtype == bool
              and np.array_equal((k == 0).all(2), f[:, :, -1]), arm + " 核或标记")
    check(all(np.array_equal(z["OO_" + key], z["OS_" + key]) for key in ("margin", "sat")),
          "同一模型两套测试诊断不匹配")
    return rec, z


def mechanism(z, bad):
    gap, sat = z["OO_margin"], z["OO_sat"]
    check(np.isfinite(gap).all(), "非有限 logit 间隔")
    a, b = gap[bad], gap[~bad]
    audit = dict(p_rounded_to_one=int(sat.sum()), saturated_but_finite=int((sat & ~bad).sum()),
                 bad_but_unsaturated=int((~sat & bad).sum()),
                 train_nonfinite=int(z["train_flags"][:, :, 0].sum()),
                 q_zeros=int((z["q"] == 0).sum()), aggregate_zeros=int((z["qbar"] == 0).sum()),
                 q_sha256=array_hash(z["q"]), aggregate_q_sha256=array_hash(z["qbar"]),
                 bad_sha256=array_hash(bad))
    if len(a) and len(b):
        audit.update(bad_gap_min_median_max=np.percentile(a, [0, 50, 100]).tolist(),
                     good_gap_min_median_max=np.percentile(b, [0, 50, 100]).tolist(),
                     good_at_or_above_bad_min=int((b >= a.min()).sum()),
                     bad_at_or_below_good_max=int((a <= b.max()).sum()))
    for arm in ("OO", "OS"):
        flags = z[arm + "_flags"]
        zero = flags[:, :, -1]
        audit[arm] = dict(counts=dict(zip(STAGES, flags.sum((0, 1)).tolist())),
                          per_checkpoint=flags.sum(1).tolist(),
                          zero_from_clean_through_kernel_inside_B=int(
                              (bad & flags[:, :, 3:].all(2)).sum()),
                          nonzero_K_inside_B=int((bad & ~zero).sum()),
                          zero_K_outside_B=int((~bad & zero).sum()))
    return audit


def repair_overlap(result, r):
    """只看部分异常且 OO 到 OS 确实发生更换的目标，区分换图数与换入换出成员。"""
    arms = [result[k] for k in ("OO", "OS", "fix_bad")]
    keep = (r > 0) & (r < 10) & np.logical_and.reduce([x["valid"] for x in arms])
    changed = exact = replacements = added = removed = 0
    for t in np.flatnonzero(keep):
        o, s, fix = [set(x["lists"][t]) for x in arms]
        if o == s:
            continue
        changed += 1
        exact += int(s == fix)
        replacements += len(s - o)
        added += len((s - o) & (fix - o))
        removed += len((o - s) & (o - fix))
    return dict(common=int(keep.sum()), changed=changed, exact=exact,
                replacements=replacements, same_additions=added, same_removals=removed)


def directions(out):
    """A 组在不同投影下复用目标。按 ID 对齐后只报告符号的描述性统计。"""
    records = []
    for name in ("A0", "A1", "A2"):
        rows = table(out / f"mask_{name}.csv")
        by_id = {row["target_id"]: row for row in rows}
        check(len(by_id) == len(rows) == 37, "部分异常目标不符")
        records.append(by_id)
    ids = sorted(records[0])
    check(all(sorted(d) == ids for d in records), "跨投影目标不一致")
    summary = {}
    for metric, eps in (("top10", 0), ("lds_loss", 1.e-12)):
        x = np.array([[float(d[t][metric + "_delta"] or "nan") for t in ids] for d in records])
        x = x[:, np.isfinite(x).all(0)]
        pos, neg = x > eps, x < -eps
        summary[metric] = dict(common=x.shape[1], positive_all=int(pos.all(0).sum()),
                               negative_all=int(neg.all(0).sum()),
                               both_signs=int((pos.any(0) & neg.any(0)).sum()),
                               some_zero=int((~pos & ~neg).any(0).sum()))
    return summary


def group(root, name, out, binding, data):
    rec, z = read_run(root / name, binding, data)
    bad = z["OO_flags"][:, :, 0]
    r = bad.sum(0)
    audit = dict(capture=rec, mechanism=mechanism(z, bad), replay={}, direct_division={})
    if name[0] == "A":
        check(np.array_equal(z["q"], data["q"]) and np.array_equal(z["qbar"], data["aggregate_q"])
              and np.array_equal(z["train_flags"], data["train_flags"]), "A 训练标记或 Q 改变")
    result = {}
    for arm, kernel in panels(z["OO_K"], z["OS_K"], bad):
        x = result[arm] = evaluate(replay(kernel, z["qbar"]), data)
        if arm in ("OO", "OS"):
            ref = evaluate(z[arm + "_score"], data)
            audit["replay"][arm] = alignment(x, ref)
            check(audit["replay"][arm]["different"] == 0, "CUDA 与 CPU 回放不等")
            if name == "A0":
                with np.load(f"runs/capture002/10_{arm}/cache.npz") as old:
                    check(rec["comparison_002"][arm] == alignment(x, evaluate(old["score"], data)),
                          "旧缓存回放结果改变")
            if name[0] == "A":
                with np.load(f"runs/capture002/10_{arm}/cache.npz") as old:
                    mismatch = int((old["test_flags"] != z[arm + "_flags"][:, :, :2]).any(2).sum())
                    audit["replay"][arm]["test_flag_changes_vs_002"] = mismatch
                    check(not mismatch, "投影种子改变了原始异常标记")
            direct = evaluate(replay(kernel, z["qbar"], direct=True), data)
            audit["direct_division"][arm] = alignment(direct, ref, strict=False)
    audit["zero_vs_fix_finite"] = alignment(result["zero"], result["fix_finite"], strict=False)
    audit["partial_repair"] = repair_overlap(result, r)
    rows = [row for arm, x in result.items() for ref in ("OO", "OS")
            for row in compare(name, arm, ref, x, result[ref], r)]
    np.savez_compressed(out / f"mix_{name}.npz", target_id=data["target_id"], r=r,
                        **{arm + "_" + key: v for arm, x in result.items() for key, v in x.items()})
    main, audit["mask"] = mask003.analyze(
        name, z["OS_K"], z["qbar"], bad,
        dict(data, score=result["OS"]["score"], zero=result["zero"]["score"]), out)
    for item in (main[0], main[2]):
        print(name, item["metric"], "n", item["n"], "actual", item["actual"],
              "equal", item["equal"], "delta", item["delta"], flush=True)
    return rows, main, audit, r, result["OS"]


def summarize(root, out):
    out.mkdir(parents=True, exist_ok=False)
    public = out / "public"
    binding = bind()
    cov = coverage003.build(out)
    public.mkdir()
    (out / "coverage.csv").rename(public / "coverage.csv")
    with np.load("runs/capture002/10_OO/cache.npz", allow_pickle=False) as old:
        data = {k: old[k] for k in (*FIELDS, "q", "aggregate_q", "train_flags")}
    runs, rs, os, comparisons, summary = {}, {}, {}, [], []
    for name in RUNS:
        rows, main, runs[name], rs[name], os[name] = group(root, name, out, binding, data)
        comparisons.extend(rows)
        summary.extend(main)
    for i, j in combinations(("A0", "A1", "A2"), 2):
        check(np.array_equal(rs[i], rs[j]), "跨投影分层不同")
        comparisons.extend(compare("cross", j + "_OS", i + "_OS", os[j], os[i], rs[i]))
    write_rows(public / "replay.csv", comparisons)
    write_rows(public / "summary.csv", summary)
    scripts = sorted(Path("tools").glob("*003.py"))
    checks = dict(inputs=binding, coverage=cov, runs=runs, directions_A=directions(out),
                  scipy=scipy.__version__,
                  numpy=np.__version__, script_sha256={p.name: digest(p) for p in scripts},
                  csv_sha256={p.name: digest(p) for p in public.glob("*.csv")})
    (public / "checks.json").write_bytes(
        (json.dumps(checks, indent=2, allow_nan=False, sort_keys=True) + "\n").encode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/capture003"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    start = time.monotonic()
    summarize(args.root, args.out)
    print("耗时", time.monotonic() - start, "秒")
