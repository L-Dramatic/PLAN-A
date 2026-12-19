"""第 005 轮。核验全部冻结选择和历史绑定再开评估，逐例数组仅写本地。"""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from basis004 import SEEDS, bound, check_q, verify_meta
from capture005 import NEW, RUNS, chosen
from capture_dattri import check, digest
from freeze005 import verify_lock
from history005 import OLD, ROOT, cross_group, history
from metrics004 import locked_pairs
from metrics005 import GRIDS, analyze, decide_both
from replay003 import alignment, evaluate
from summarize_001 import read
from swap import write_rows


def stats(values):
    return dict(min=min(values), mean=float(np.mean(values)), max=max(values))


def grid_audit(rows, meta):
    """重算两折候选顺序、共同分母、argmin（平手取小）与粗细重叠点。"""
    picked = chosen(rows)
    for f in (0, 1):
        shared, counts = {}, set()
        for m in GRIDS:
            items = [r for r in rows if r["calibration_fold"] == f and r["method"] == m]
            grid = meta["grids"][m]
            check([r["lambda_value"] for r in items] == grid, "候选或顺序变化")
            for j, r in enumerate(items):
                lam, xi, df = r["lambda_value"], r["mean_xi"], r["df"]
                counts.add((r["n_calibration"], r["excluded_zero"]))
                check(0 <= xi <= 1 + 1e-9 and 0 < df <= 2048 and r["distance"] == abs(xi-.5)
                      and r["boundary"] == (j in (0, len(items)-1))
                      and shared.setdefault(lam, (xi, df)) == (xi, df), "校准统计或共同候选不符")
            best = min(items, key=lambda r: (r["distance"], r["lambda_value"]))
            check(best["selected"] and picked[m, f] == best["lambda_value"], "校准错误")
        n, zero = counts.pop()
        check(not counts and n > 0 and zero >= 0 and n+zero == meta["counts"][f], "校准分母")
    return picked


def selection_stats(table, group):
    picks = [r for r in table if r["group"] == group and r["selected"]]
    detail, selected = {}, {}
    for m in GRIDS:
        rows = [r for r in picks if r["method"] == m]
        values = selected[m] = {(r["seed"], r["ensemble_id"], r["calibration_fold"]): r["lambda_value"]
                                for r in rows}
        check(len(values) == len(rows) == 80, "选择次数")
        counts = Counter(values.values())
        detail[m] = dict(frequency={str(k): counts[k] for k in sorted(counts)},
                         boundary_hits=sum(r["boundary"] for r in rows),
                         excluded_zero=sum(r["excluded_zero"] for r in rows),
                         folds_disagree=sum(values[s, j, 0] != values[s, j, 1]
                                            for s in SEEDS for j in range(10)),
                         **{k: stats([r[k] for r in rows]) for k in ("distance", "df", "mean_xi")})
    detail["grid_changed"] = sum(v != selected["SI-fine"][k] for k, v in selected["SI"].items())
    return detail


def validate_log(folder, name, meta, rec):
    logs = read(folder / "diagnostics.json")
    old = read(ROOT / name / "diagnostics.json")
    rows = read(folder / "selection.json")
    check(len(logs) == len(old) == 10 and len(rows) == 880, "检查点数或候选总数")
    owners = {m: [] for m in (*NEW, *OLD)}
    for j, (cur, prev) in enumerate(zip(logs, old)):
        check(cur["ensemble_id"] == prev["ensemble_id"] == j
              and all(cur[k] == prev[k] for k in ("x_sha256", "z_sha256"))
              and cur["rank"] == 2048 and cur["min_eigen"] > 0 and abs(cur["df512"]-512) < 1e-8,
              "投影或谱发生变化")
        picked = grid_audit([r for r in rows if r["ensemble_id"] == j], meta)
        required = {meta["fixed"]["lambda64"]: "Fixed-A"}
        for m in GRIDS:
            for f in (0, 1):
                required.setdefault(picked[m, f], m)
        if name[1:] == "101":
            required.setdefault(0., "Joint")
            required.setdefault(prev["ridge"]["lambda64"], "DF512")
        solves = cur["solvers"]
        check([(s["lam"], s["owner"]) for s in solves] == list(required.items()), "重复或遗漏求解")
        for s in solves:
            check(np.isfinite(s["relative_residual"]) and s["relative_residual"] >= 0
                  and (s["relative_residual"] <= .001 or s["cpu_check"]), "复核残差")
            owners[s["owner"]].append(s)
    t = {k: sum(r[k] for r in logs) for k in ("projection_s", "gradient_and_load_s", "gram_s",
         "selection_s", "scatter_s", "aggregate_s", "verification_s")}
    for m, items in owners.items():
        t[m+"_solve_s"] = sum(s["solve_s"] for s in items)
    t["other_s"] = rec["elapsed_s"] - sum(t.values())
    check(min(t.values()) >= 0, "耗时重复计费")
    t["fixed_through_K_s"] = sum(t[k] for k in ("gradient_and_load_s", "projection_s",
                                                 "gram_s", "Fixed-A_solve_s"))
    t.update(elapsed_s=rec["elapsed_s"], peak_MiB=rec["peak_MiB"])
    checks = dict(min_eigen=min(r["min_eigen"] for r in logs),
                  fixed_df=stats([r["fixed_df"] for r in logs]),
                  max_df_error=max(abs(r["df512"] - 512) for r in logs),
                  projections_matched=len(logs),
                  solves={m: dict(n=len(v), max_residual=max(s["relative_residual"] for s in v),
                                  cpu_checks=[s["cpu_check"] for s in v if s["cpu_check"]])
                          for m, v in owners.items() if v})
    return rows, t, checks


def load_scores(folder, group, seed, rec, fold, data, results):
    replay = {}
    with np.load(folder / "cache.npz", allow_pickle=False) as z:
        check(str(z["group"]) == group and int(z["seed"]) == seed
              and np.array_equal(z["fold"], fold)
              and all(np.array_equal(z[k], data[k]) for k in ("target_id", "train_id")),
              "分数的组、种子、折或 ID 错位")
        q = check_q(group, z["q"], z["qbar"])
        check(all(rec[k] == v for k, v in q.items()), "Q 绑定")
        methods = (*NEW, *OLD) if seed == 101 else NEW
        for m in methods:
            score = z[m]
            check(score.shape == (5000, 299) and score.dtype == np.float32, "分数形状或类型")
            result = evaluate(score, data)
            if m in OLD:
                replay[m] = alignment(result, results[m][seed])
                check(replay[m]["different"] == 0, "重放分数变化")
            else:
                results.setdefault(m, {})[seed] = result
    check(replay == rec["replay"], "重放检查")


def main(out, captures, frozen):
    begin = perf_counter()
    results, data, old = history()
    fold, meta = verify_lock(frozen, data)
    pairs = locked_pairs(data)[111]
    check(np.array_equal(fold[pairs[:, 0]], fold[pairs[:, 1]]), "跨折配对")
    binding, pinned = bound(), {}
    selection, costs = [], []
    lock_sha = digest(frozen / "lock.json")
    # 先检查全部 80 个投影和两网格的选择，再读取新分数。
    for name in RUNS:
        folder, g, s = captures / name, name[0], int(name[1:])
        rec = read(folder / "run.json")
        verify_meta(rec, g, s, 2048, binding)
        history_run = old["groups"][g]["runs"][str(s)]
        check(not rec["tf32"] and rec["lock_sha256"] == lock_sha
              and rec["script_sha256"] == digest("tools/capture005.py")
              and rec["si_sha256"] == digest("tools/si005.py")
              and all(rec[k] == history_run[k] for k in ("q_sha256", "qbar_sha256"))
              and set(rec["hashes"]) == {"cache.npz", "diagnostics.json", "selection.json"}
              and all(digest(folder / k) == v for k, v in rec["hashes"].items()), "采集哈希或设置")
        rows, timing, log = validate_log(folder, name, meta, rec)
        selection.extend(dict(group=g, seed=s, **r) for r in rows)
        costs.append(dict(group=g, seed=s, **timing))
        pinned[name] = dict(run_sha256=digest(folder / "run.json"), **rec, **log)
    print("已核对全部投影与冻结选择", len(selection), flush=True)

    out.mkdir(parents=True, exist_ok=False)
    public = out / "public"
    public.mkdir()
    summary, direct, groups = [], [], {}
    for g in "AB":
        for s in SEEDS:
            name = f"{g}{s}"
            load_scores(captures / name, g, s, pinned[name], fold, data, results[g])
        rows, paired, checks = analyze(g, results[g], data, out)
        summary.extend(rows)
        direct.extend(paired)
        groups[g] = dict(checks, calibration=selection_stats(selection, g))
    cross = cross_group(results)
    decision = decide_both(groups)
    for name, rows in (("summary", summary), ("direct", direct), ("cross_group", cross),
                       ("selection", selection), ("costs", costs)):
        write_rows(public / (name + ".csv"), rows)
    audit = dict(frozen=meta, lock_sha256=lock_sha, timing=read(frozen / "timing.json"),
                 fold_pairs=np.bincount(fold[pairs[:, 0]]).tolist(),
                 history=old, runs=pinned, groups=groups, decision=decision,
                 csv_sha256={p.name: digest(p) for p in public.glob("*.csv")},
                 script_sha256={p.name: digest(p) for p in Path("tools").glob("*005.py")})
    (public / "checks.json").write_bytes(
        (json.dumps(audit, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())
    print(decision, f"CPU 汇总 {perf_counter()-begin:.3f} 秒")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frozen", type=Path, default=Path("runs/frozen005"))
    p.add_argument("--captures", type=Path, default=Path("runs/capture005"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    main(args.out, args.captures, args.frozen)
