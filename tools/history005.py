"""第 005 轮 CPU 起点。复核第 004 轮 Joint、Ridge，分别核算跨组同种子和异种子。"""
import argparse
from itertools import permutations
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from basis004 import SEEDS, SS, bound
from capture002 import FIELDS
from capture_dattri import check, digest
from factorial002 import overlap
from metrics004 import PAIRS, compare, locked_pairs
from replay003 import alignment, evaluate
from summarize_001 import read, table
from summarize004 import diagnostics, load_cache
from swap import mean, write_rows


PUBLIC = Path("reports/004")
ROOT = Path("runs/capture004")
CHECKS_004 = "8bbddb059aa0c18095d5d08b769463b7ba64f49aa5bb131cf2f2d964aae140c8"
OLD = {"Joint": "Joint", "DF512": "Ridge"}
METHODS = (*OLD, "Fixed-A", "SI", "SI-fine")


def cross_group(results):
    """固定两组全部可比方法和种子的名单交集，与 LDS 的有效性分开。"""
    check(set(results) == {"A", "B"} and set(results["A"]) == set(results["B"])
          and set(results["A"]) <= set(METHODS) and results["A"], "跨组方法不一致")
    masks = []
    for group, methods in results.items():
        for method, runs in methods.items():
            check(set(runs) == set(SEEDS), "需要四个固定投影种子")
            for s, x in runs.items():
                check(x.get("seed", s) == s and x.get("group", group) == group
                      and x.get("method", method) == method, "组、方法或种子错配")
                ids, valid = x["lists"], x["valid"]
                check(valid.ndim == 1 and valid.dtype == bool and ids.shape == (len(valid), 10)
                      and ids.dtype.kind in "iu" and np.all(ids[valid] >= 0)
                      and np.all(np.diff(np.sort(ids[valid], axis=1), axis=1) > 0),
                      "同类名单格式或训练 ID 有误")
                masks.append(valid)
    valid = np.logical_and.reduce(masks)
    same = tuple(zip(SEEDS, SEEDS))
    different = tuple(permutations(SEEDS, 2))
    rows = []
    for method in METHODS:
        if method not in results["A"]:
            continue
        a, b = ({s: results[g][method][s]["lists"][valid] for s in SEEDS} for g in ("A", "B"))

        def distance(x, y, pairs):
            return np.stack([10 - overlap(x[s], y[t]) for s, t in pairs]).mean(axis=0)

        def lost_first(x, y):
            return np.stack([~(x[s][:, :1] == y[s]).any(axis=1) for s in SEEDS])

        da, db = distance(a, a, PAIRS), distance(b, b, PAIRS)
        ds, dt = distance(a, b, same), distance(a, b, different)
        ab, ba = lost_first(a, b), lost_first(b, a)
        rows.append(dict(method=method, targets=len(valid), n_lists=int(valid.sum()),
                         within_pairs_each=len(PAIRS), different_pairs=len(different),
                         same_pairs=len(same), within_A=mean(da), within_B=mean(db),
                         cross_different=mean(dt), cross_same=mean(ds),
                         excess=mean(dt - (da + db) / 2),
                         first_trials_each=int(ab.size), first_lost_A_to_B=int(ab.sum()),
                         first_lost_B_to_A=int(ba.sum()), first_A_to_B=mean(ab.mean(0)),
                         first_B_to_A=mean(ba.mean(0)), first_both=mean(np.stack([ab, ba]).mean((0, 1)))))
    return rows


def check_table(group, rows, name):
    """在两方法交集上核对第 004 轮公开分母与每行结果。跳过原表相对 Split 的差值。"""
    def key(row):
        return row["method"], row["scope"], row["seeds"], str(row.get("cohort", ""))

    old = [r for r in table(PUBLIC / name) if r["group"] == group and r["method"] in OLD.values()]
    ref = {key(row): row for row in old}
    check(len(ref) == len(old) == len(rows), "旧表行数不符 " + name)
    for row in rows:
        label = dict(row, method=OLD[row["method"]])
        saved = ref.pop(key(label))
        for field, value in label.items():
            if field == "comparison" or field.startswith("delta_"):
                continue
            if isinstance(value, float):
                same = abs(float(saved[field]) - value) <= 1.e-12
            else:
                same = saved[field] == ("" if value is None else str(value))
            check(same, f"第 004 轮 {name} 不符 {group} {key(label)} {field}")


def history():
    """核对八套采集配置与逐模型诊断，复算两种旧方法的组内表。只读历史文件。"""
    check(digest(PUBLIC / "checks.json") == CHECKS_004, "第 004 轮公开摘要改变")
    old = read(PUBLIC / "checks.json")
    for folder, hashes in ((PUBLIC, old["csv_sha256"]), (Path("tools"), old["script_sha256"])):
        for name, expected in hashes.items():
            check(digest(folder / name) == expected, "第 004 轮表或脚本改变 " + name)
    binding = bound()
    check(old["ss002_sha256"] == digest(SS), "SS 输入改变")
    with np.load(SS, allow_pickle=False) as z:
        data = {k: z[k] for k in FIELDS}
    cohorts = locked_pairs(data)
    results, groups = {}, {}
    for group in ("A", "B"):
        methods = results[group] = {m: {} for m in OLD}
        records, projections = {}, set()
        for seed in SEEDS:
            folder = ROOT / f"{group}{seed}"
            z, rec = load_cache(folder, group, seed, 2048, binding, data)
            path = folder / "diagnostics.json"
            check(rec["diagnostics_sha256"] == digest(path)
                  and rec["script_sha256"] == old["script_sha256"]["capture004.py"]
                  and rec["solver_sha256"] == old["script_sha256"]["solve004.py"]
                  and not rec["tf32"] and rec["grad_batches"] == dict(train=100, test=10),
                  "第 004 轮诊断、代码或运行配置改变")
            logs = read(path)
            check(dict(rec, methods=diagnostics(logs)) == old["groups"][group]["runs"][str(seed)],
                  f"第 004 轮 {group}{seed} 采集或诊断与公开记录不一致")
            projections.update((x["x_sha256"], x["z_sha256"]) for x in logs)
            for method, original in OLD.items():
                score = z[original]
                check(score.shape == (5000, 299) and score.dtype == np.float32, "旧分数形状或精度")
                methods[method][seed] = evaluate(score, data)
            check(rec["author"] == alignment(methods["Joint"][seed], evaluate(z["author"], data)),
                  "Joint 作者路径不符")
            records[str(seed)] = dict(run_sha256=digest(folder / "run.json"),
                                      cache_sha256=rec["cache_sha256"],
                                      diagnostics_sha256=rec["diagnostics_sha256"],
                                      q_sha256=rec["q_sha256"], qbar_sha256=rec["qbar_sha256"])
        check(len(projections) == 40, "检查点或投影重复")
        rows, paired, *_ = compare(group, "old", tuple(OLD), methods, cohorts)
        check_table(group, rows, "summary.csv")
        check_table(group, paired, "paired.csv")
        groups[group] = dict(runs=records, projections=len(projections), summary_rows=len(rows),
                             paired_rows=len(paired),
                             within=[row for row in rows if row["scope"] == "all"],
                             pairs=[row for row in paired if row["scope"] == "all"])
    checks = dict(checks_004_sha256=CHECKS_004, groups=groups, cross=cross_group(results))
    return results, data, checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    start = perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    _, _, audit = history()
    write_rows(out / "cross_group.csv", audit["cross"])
    (out / "checks.json").write_bytes(
        (json.dumps(audit, allow_nan=False, indent=2, sort_keys=True) + "\n").encode())
    print(f"CPU 历史复核 {perf_counter() - start:.3f} 秒")
