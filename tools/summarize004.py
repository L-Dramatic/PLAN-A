"""第四轮离线汇总。复算历史口径和四法指标，逐例仅保留在 public 外。"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy

from basis004 import METHODS, SEEDS, SS, bound, check_q, verify_meta
from capture002 import FIELDS
from capture_dattri import check, digest
from history004 import historical, repeat3
from metrics004 import analyze, decide_both
from replay003 import alignment, evaluate
from summarize_001 import read
from swap import write_rows


def load_cache(folder, group, seed, width, binding, data):
    rec = read(folder / "run.json")
    verify_meta(rec, group, seed, width, binding)
    path = folder / "cache.npz"
    check(digest(path) == rec["cache_sha256"], "缓存有变")
    with np.load(path, allow_pickle=False) as f:
        check(int(f["seed"]) == seed and (width == 512 or f["group"].item() == group),
              "缓存与投影种子或权重不符")
        check(all(np.array_equal(data[k], f[k]) for k in ("target_id", "train_id")), "ID 错位")
        z = dict(f)
    check(all(rec[key] == value for key, value in check_q(group, z["q"], z["qbar"]).items()),
          "Q 与原始记录不符")
    return z, rec


def controls(root, binding, data, out):
    runs, records = [], []
    for seed in range(3):
        z, rec = load_cache(root / f"SS{seed}", "A", seed, 512, binding, data)
        check(rec["script_sha256"] == digest("tools/basis004.py"), "SS 脚本有变")
        runs.append(evaluate(z["score"], data))
        if not seed:
            with np.load(SS) as f:
                check(alignment(runs[0], evaluate(f["score"], data)) == rec["vs_002"], "SS 回放")
        records.append(rec)
    np.savez_compressed(out / "SS512.npz", target_id=data["target_id"],
                        lists=np.stack([r["lists"] for r in runs]), rho=np.stack([r["rho"] for r in runs]))
    return dict(runs=records, comparison=repeat3(runs, data["grad_nonfinite_count"]))


def interval(values):
    return [min(values), max(values)]


def diagnostics(records):
    check([v["ensemble_id"] for v in records] == list(range(10)) and
          all(len(v["blocks"]) == 4 for v in records), "模型号或块数")
    full, ridge = [[v[k] for v in records] for k in ("joint", "ridge")]
    blocks = [b for v in records for b in v["blocks"]]
    first = [v["blocks"][0] for v in records]
    check(all(b["lambda64"] == 0 for b in full + blocks)
          and all(v["lambda64"] > 0 and abs(v["df64"] - 512) < 1.e-9 for v in ridge),
          "正则化或自由度目标有变")
    result = {}
    for method, values in zip(METHODS, (full, blocks, first, ridge)):
        cost = sum(v["solve_s"] for v in values)
        traces = [v["fitted_trace"] for v in values]
        if method == "Split":
            cost += sum(v["merge_s"] for v in records)
            traces = np.asarray(traces).reshape(10, 4).mean(axis=1).tolist()
        result[method] = dict(
            solves=len(values), solve_s=cost, fitted_trace=interval(traces),
            rank32=interval([v["rank32"] for v in values]),
            rank64=interval([v["rank64"] for v in values]),
            min_gram_eigenvalue=min(v["min_eigen"] for v in values),
            lambda64=interval([v["lambda64"] for v in values]),
            relative_residual=interval([v["relative_residual"] for v in values]),
            svd_checks=sum(v["svd_recheck"] for v in values),
            cpu_checks=[v["cpu_check"] for v in values if v["cpu_check"] is not None])
    result["Ridge"].update(spectrum_s=sum(v["spectrum_s"] for v in ridge),
                           df64=interval([v["df64"] for v in ridge]),
                           df32_lambda=interval([v["df32_lambda"] for v in ridge]))
    return result


def main_group(root, group, binding, data, out):
    results, records, projections = {m: {} for m in METHODS}, {}, set()
    for seed in SEEDS:
        folder = root / f"{group}{seed}"
        z, rec = load_cache(folder, group, seed, 2048, binding, data)
        details = folder / "diagnostics.json"
        check(rec["diagnostics_sha256"] == digest(details)
              and rec["script_sha256"] == digest("tools/capture004.py")
              and rec["solver_sha256"] == digest("tools/solve004.py")
              and not rec["tf32"] and rec["grad_batches"] == dict(train=100, test=10),
              "诊断、代码或运行配置变化")
        logs = read(details)
        for v in logs:
            projections.add((v["x_sha256"], v["z_sha256"]))
        for method in METHODS:
            check(z[method].dtype == np.float32 and z[method].shape == (5000, 299), "分数维度")
            results[method][seed] = dict(evaluate(z[method], data), group=group, seed=seed, method=method)
        check(rec["author"] == alignment(results["Joint"][seed], evaluate(z["author"], data)),
              "作者路径交叉核对")
        records[seed] = dict(rec, methods=diagnostics(logs))
    check(len(projections) == 40, "不同检查点或种子产生重复的 X、Z")
    rows, pairs, audit = analyze(group, results, data, out)
    for row in rows:
        runs = [records[int(s)] for s in row["seeds"].split()]
        cost = [r["methods"][row["method"]] for r in runs]
        # 对该行所含种子取每次完整运行的均值。Single 属于 Split 第一块，禁止相加。
        row.update(shared_projection_s=float(np.mean([r["projection_s"] for r in runs])),
                   solve_s=float(np.mean([c["solve_s"] for c in cost])),
                   ridge_spectrum_s=float(np.mean([c.get("spectrum_s", 0.) for c in cost])),
                   shared_peak_MiB=max(r["peak_MiB"] for r in runs))
    audit["runs"] = {str(seed): rec for seed, rec in records.items()}
    return rows, pairs, audit


def summarize(root, basis, out):
    task = Path("reports/004/TASK.md")
    if not task.exists():
        task = Path("CODEX_NEXT.md")
    check(digest(task) == "797900c41e1d4511924c28c08a2050cdbddbc0788b79ce200151bbeb1cb5ec6e",
          "第四轮任务书有变")
    out.mkdir(parents=True, exist_ok=False)
    public = out / "public"
    public.mkdir()
    binding = bound()
    history = historical(out)
    with np.load("runs/capture002/10_OO/cache.npz") as z:
        data = {k: z[k] for k in (*FIELDS, "grad_nonfinite_count")}
    ss = controls(basis, binding, data, out)
    rows, paired, groups = [], [], {}
    for group in ("A", "B"):
        sr, pr, audit = main_group(root, group, binding, data, out)
        rows.extend(sr)
        paired.extend(pr)
        groups[group] = audit
        print(group, audit["decision"])
    write_rows(public / "summary.csv", rows)
    write_rows(public / "paired.csv", paired)
    result = dict(history=history, ss512=ss, groups=groups, decision=decide_both(groups),
                  scipy=scipy.__version__, numpy=np.__version__, ss002_sha256=digest(SS),
                  task_sha256=digest(task),
                  script_sha256={p.name: digest(p) for p in sorted(Path("tools").glob("*004.py"))},
                  csv_sha256={p.name: digest(p) for p in public.glob("*.csv")})
    blob = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    (public / "checks.json").write_bytes(blob.encode())
    print("decision", result["decision"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--basis", type=Path, default=Path("runs/basis004"))
    parser.add_argument("--root", type=Path, default=Path("runs/capture004"))
    parser.add_argument("--out", type=Path, required=True)
    cfg = parser.parse_args()
    start = perf_counter()
    summarize(cfg.root, cfg.basis, cfg.out)
    print("elapsed_s", perf_counter()-start)
