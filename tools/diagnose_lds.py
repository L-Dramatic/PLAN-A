"""离线重算探索目标的 LDS，比较本人、同类和跨类归因。"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import numpy as np
from scipy.stats import rankdata

REQUIRED = "score indices truth target_id label margin group explore".split()
NAN = float("nan")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    with np.load(path, allow_pickle=False) as f:
        missing = set(REQUIRED) - set(f.files)
        check(not missing, f"缺字段 {sorted(missing)}")
        data = {k: f[k] for k in REQUIRED + (["official_lds"] if "official_lds" in f else [])}
    a, b, z = (data[k] for k in ("score", "indices", "truth"))
    check(a.ndim == b.ndim == z.ndim == 2, "score、indices、truth 必须是二维数组")
    t, n = a.shape
    s, k = b.shape
    check(a.dtype.kind == "f" and z.dtype.kind == "f", "score 和 truth 应为浮点数")
    check(n > 0 and s >= 3 and 0 < k < t and z.shape == (s, n), "子集数、大小或真值维度不匹配")
    check(b.dtype.kind in "iu" and b.min() >= 0 and b.max() < t, "indices 需为零起始且无越界的整数")
    ordered = np.sort(b, axis=1)
    check(not (ordered[:, 1:] == ordered[:, :-1]).any(), "单个子集中出现重复训练索引")
    check(len(np.unique(ordered, axis=0)) == s, "不同重训行的子集重复，请先按预定规则处理重复训练")
    for key in set(data) - {"score", "indices", "truth"}:
        check(data[key].shape == (n,), f"{key} 必须与测试列一一对应")
    for key in ("target_id", "group", "label"):
        x = data[key]
        check(x.dtype.kind in "iuU", f"{key} 应为整数或 Unicode 字符串")
        check(all(str(v) and str(v) == str(v).strip() for v in x), f"{key} 有空值或首尾空格")
    check(len(np.unique(data["target_id"])) == n, "target_id 重复")
    if "official_lds" in data:
        check(data["official_lds"].dtype.kind == "f", "official_lds 应为浮点数")
    flag = data["explore"]
    check(flag.dtype.kind in "biu" and np.isin(flag, [0, 1]).all(), "explore 只能是布尔值或整数 0/1")
    seen = {}
    for g, label, split in zip(data["group"], data["label"], flag):
        key = (label, split)
        check(seen.setdefault(g, key) == key, "同一原图组跨分区或具有多个标签")
    keep = np.flatnonzero(flag)
    check(keep.size > 0, "没有探索目标")
    margin = data["margin"]
    check(margin.dtype.kind in "iuf" and np.isfinite(margin[keep]).all(), "探索组的独立间隔必须为有限实数")
    # 不计算或导出确认目标的逐例统计。
    return {name: (v if name == "indices" else v[..., keep]) for name, v in data.items()}


def norm_ranks(x):
    ok = np.isfinite(x).all(axis=0)
    # 新版 SciPy 对 float32 输入可能返回 float32 秩，统一用双精度中心化和归一化。
    r = rankdata(np.where(ok[None, :], x, 0), axis=0, method="average").astype(np.float64)
    r -= r.mean(axis=0)
    den = np.linalg.norm(r, axis=0)
    ok &= den > 0
    r[:, ok] /= den[ok]
    r[:, ~ok] = np.nan
    return r, ok


def group_mean(values, groups):
    """每组内有效值等权，再给每个有效原图组相同权重。"""
    val = np.asarray(values, dtype=float)
    valid = np.isfinite(val)
    if not valid.any():
        return NAN
    _, codes = np.unique(np.asarray(groups)[valid], return_inverse=True)
    return float(np.mean(np.bincount(codes, weights=val[valid]) / np.bincount(codes)))


def save_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def run(path, out, gap):
    check(np.isfinite(gap) and gap >= 0, "max-gap 必须是非负有限数")
    check(not out.exists(), "输出目录已存在，必须使用新目录")
    d = load(path)
    a, ix, z = d["score"], d["indices"], d["truth"]
    ids, groups, labels = (d[k] for k in ("target_id", "group", "label"))
    margins = d["margin"].astype(np.float64)
    # 整列出现非有限分数就作废，不能在不同目标上悄悄使用不同子集。
    bad = ~np.isfinite(a).all(axis=0)
    with np.errstate(invalid="ignore", over="ignore"):
        pred = np.stack([np.sum(a[sub], axis=0, dtype=np.float64) for sub in ix])
    pred[:, bad] = np.nan
    p, vp = norm_ranks(pred)
    y, vy = norm_ranks(z)
    # 第 i 行固定真值，第 j 列为供体预测。秩内积即跨子集 Spearman。
    rho = np.clip(y.T @ p, -1., 1.)
    truth_rho = np.clip(y.T @ y, -1., 1.)
    own = rho.diagonal()
    n = len(ids)
    rows = []
    out.mkdir(parents=True, exist_ok=False)
    with (out / "pairs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["target_id", "donor_id", "kind", "donor_minus_target_margin",
                    "donor_prediction_valid", "lds", "truth_corr"])
        for i in range(n):
            r = dict(target_id=ids[i], group=groups[i], label=labels[i], margin=margins[i],
                     nonfinite_input=int(bad[i] or not np.isfinite(z[:, i]).all()),
                     prediction_valid=int(vp[i]), truth_valid=int(vy[i]), own=own[i])
            if "official_lds" in d:
                r["official_lds"] = d["official_lds"][i]
                r["own_minus_official"] = own[i] - r["official_lds"]
            diff = margins - margins[i]
            eligible = (groups != groups[i]) & (np.abs(diff) <= gap)
            for kind, relation in (("same", labels == labels[i]), ("cross", labels != labels[i])):
                pool = np.flatnonzero(eligible & relation)
                for j in pool:
                    w.writerow([ids[i], ids[j], kind, diff[j], int(vp[j]), rho[i, j], truth_rho[i, j]])
                use = pool[vp[pool]]
                r[kind + "_eligible_groups"] = len(np.unique(groups[pool]))
                r[kind + "_usable_groups"] = len(np.unique(groups[use]))
                r[kind + "_mean_abs_gap"] = group_mean(abs(diff[use]), groups[use])
                r[kind + "_mean_signed_gap"] = group_mean(diff[use], groups[use])
                r[kind] = group_mean(rho[i, use], groups[use])
                r[kind + "_truth_corr"] = group_mean(truth_rho[i, use], groups[use])
            r["joint"] = int(all(np.isfinite(r[k]) for k in ("own", "same", "cross")))
            r["own_minus_same"] = r["own"] - r["same"]
            r["same_minus_cross"] = r["same"] - r["cross"]
            rows.append(r)
    save_table(out / "cases.csv", rows)
    joint = np.array([bool(r["joint"]) for r in rows])
    metrics = ["own", "same", "cross", "own_minus_same", "same_minus_cross",
               "same_mean_abs_gap", "cross_mean_abs_gap", "same_mean_signed_gap",
               "cross_mean_signed_gap", "same_truth_corr", "cross_truth_corr"]
    # 只在三个条件都有定义的目标上做主比较，另给出全探索组分母。
    group_rows = []
    for g in np.unique(groups):
        selected = [rows[j] for j in np.flatnonzero((groups == g) & joint)]
        info = dict(group=g, n_targets=int((groups == g).sum()), n_joint=len(selected))
        for key in metrics:
            x = [r[key] for r in selected if np.isfinite(r[key])]
            info[key] = float(np.mean(x)) if x else NAN
        group_rows.append(info)
    save_table(out / "groups.csv", group_rows)

    def stats(x):
        x = np.asarray(x)
        ok = np.isfinite(x)
        return {"valid": int(ok.sum()), "invalid": int((~ok).sum()),
                "mean": float(np.mean(x[ok])) if ok.any() else None}

    def coverage(mask):
        total = len(group_rows)
        covered = len(np.unique(groups[mask]))
        return dict(targets=int(mask.sum()), target_fraction=float(mask.mean()),
                    groups=covered, group_fraction=covered / total)

    summary = {
        "scope": "explore_only", "input_sha256": digest(path), "max_gap": gap,
        "train": len(a), "subset_count": len(ix), "subset_size": ix.shape[1],
        "explore_targets": n, "explore_groups": len(group_rows),
        "invalid_prediction_targets": int((~vp).sum()), "invalid_truth_targets": int((~vy).sum()),
        "invalid_own_fraction": float((~(vp & vy)).mean()),
        "all_targets": {k: stats([r[k] for r in rows]) for k in ["own", "same", "cross"]},
        "coverage": {"joint": coverage(joint)},
        "joint_group_weighted": {k: stats([g[k] for g in group_rows]) for k in metrics},
        "status": "descriptive" if joint.any() else "no_joint_comparison",
    }
    for kind in ("same", "cross"):
        summary["coverage"][kind + "_eligible"] = coverage(
            np.array([r[kind + "_eligible_groups"] > 0 for r in rows]))
        summary["coverage"][kind + "_valid_own_and_match"] = coverage(
            np.array([np.isfinite(r[kind]) and np.isfinite(r["own"]) for r in rows]))
    if "official_lds" in d:
        ref = d["official_lds"]
        both = np.isfinite(ref) & np.isfinite(own)
        summary["official_check"] = {
            "invalid_status_disagreements": int((np.isfinite(ref) != np.isfinite(own)).sum()),
            "paired_finite": int(both.sum()),
            "max_abs_error": float(abs(ref[both] - own[both]).max()) if both.any() else None}
    np.savez_compressed(out / "raw.npz", target_id=ids, subset_sums=pred, truth=z)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--max-gap", type=float, required=True, help="事前指定的最大绝对 logit 间隔差")
    args = cli.parse_args()
    result = run(args.input, args.out, args.max_gap)
    print(result["status"], result["coverage"]["joint"])
