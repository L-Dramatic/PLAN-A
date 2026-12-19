"""从第 002 轮缓存复算 TRAK-10 的 OO 至 OS 变化，不重新匹配。"""
import argparse
import json
from pathlib import Path

import numpy as np

from diagnose_lds import check, digest, norm_ranks
from factorial002 import evaluate, fixed_pairs, overlap, strata, topk
from summarize_001 import read, table
from swap import mean, write_rows
from verify002 import sha


def guard_targets(ids, explore, expected_sha):
    """只有已锁定的探索 ID、列顺序和分区同时通过才允许取分。"""
    check(ids.shape == explore.shape == (299,) and ids.dtype.kind in "iu"
          and (explore == 1).all() and len(np.unique(ids)) == 299
          and sha(ids.tobytes()) == expected_sha, "探索目标 ID 或分区不符")


def read_arm(arm, checks):
    path = Path("runs/capture002") / f"10_{arm}/cache.npz"
    check(digest(path) == checks["capture"]["runs"]["10_" + arm]["cache_sha256"],
          f"第 002 轮 {arm} 缓存已变")
    metadata = checks["previous"]["metadata_sha256"]
    with np.load(path, allow_pickle=False) as z:
        guard_targets(z["target_id"], z["explore"], metadata["target_id"])
        for k, h in metadata.items():
            check(sha(z[k].tobytes()) == h, f"{arm} 元数据未对齐 {k}")
        return {k: z[k] for k in ("score", "indices", "truth", "official_lds", "label",
                                   "train_label", "train_id", "target_id", "test_flags",
                                   "grad_nonfinite_count")}


def pair_columns(ids, locked, rows):
    # 固定表中每种方法各列一遍原始匹配。只取一份，保留 common=0 的配对信息。
    base = [row for row in rows if row["method"] == "cosine"]
    initial = np.array([(int(row["i"]), int(row["j"])) for row in base])
    common = np.array([row["common"] == "1" for row in base])
    check(np.array_equal(initial[common], locked), "原配对方向或成员已变")
    columns = fixed_pairs(ids, initial)
    matched, kept = np.zeros((2, len(ids)), bool)
    matched[columns] = True
    kept[columns[common]] = True
    return columns[common], matched, kept


def gap_quartiles(score, train_label, label, common):
    """无效列不参与四分位。切点并列均归入左边的一组。"""
    gap = np.full(len(label), np.nan)
    for j in np.flatnonzero(common):
        v = np.sort(score[train_label == label[j], j].astype(np.float64))
        check(len(v) >= 11 and np.isfinite(v).all() and v[-1] > v[0], "同类边界无定义")
        gap[j] = (v[-10] - v[-11]) / (v[-1] - v[0])
    cuts = np.quantile(gap[common], [.25, .5, .75])
    quartile = np.zeros(len(label), dtype=int)
    quartile[common] = 1 + np.searchsorted(cuts, gap[common], side="left")
    return gap, cuts, quartile


def build(out: Path):
    checks = read(Path("reports/002/checks.json"))
    oo, os = (read_arm(arm, checks) for arm in ("OO", "OS"))
    ids = oo["target_id"]
    source, frozen = Path("runs/diag01/swap/pairs.csv"), Path("runs/verify002/pairs.npy")
    pin = checks["previous"]["pairs"]
    check(digest(source) == pin["source_sha256"] and digest(frozen) == pin["npy_sha256"],
          "配对来源不一致")
    locked = np.load(frozen, allow_pickle=False)
    check(locked.shape == (105, 2) and sha(locked.tobytes()) == pin["pairs_sha256"], "固定配对")
    pairs, matched, kept = pair_columns(ids, locked, table(source))

    flags = oo["test_flags"][:, :, 0]
    check(flags.shape == (10, 299) and flags.dtype.kind == "b", "OO 异常掩码")
    r = flags.sum(axis=0)
    check(np.array_equal(r, oo["grad_nonfinite_count"]), "OO 异常数与逐模型标记不一致")
    groups = strata(r, 10)
    check([int(g.sum()) for g in groups.values()] == [299, 260, 37, 2] and r.sum() == 151,
          "第 002 轮 OO 异常分层不符")
    truth = norm_ranks(oo["truth"])[0]
    rho, lists, audit = {}, {}, {}
    for arm, data in (("OO", oo), ("OS", os)):
        rho[arm], _, audit[arm] = evaluate(data, pairs, truth)
        check(audit[arm]["official_status_disagreements"] == 0
              and audit[arm]["max_lds_error"] < 3e-8, f"{arm} LDS 与第 002 轮不一致")
        lists[arm] = topk(data["score"], data["train_id"], data["train_label"], data["label"])

    a, va, ta = lists["OO"]
    b, vb, tb = lists["OS"]
    x, y = rho["OO"], rho["OS"]
    common = va & vb
    check(np.array_equal(common, np.isfinite(x) & np.isfinite(y))
          and common.sum() == 297 and common[kept].all(), "共同有效分母不符")
    replaced, drop5 = np.full((2, len(ids)), -1, dtype=int)
    replaced[common] = 10 - overlap(a[common], b[common])
    drop5[common] = (~(a[common, :5, None] == b[common, None, :]).any(axis=2)).sum(axis=1)
    gap, cuts, q = gap_quartiles(oo["score"], oo["train_label"], oo["label"], common)
    check(np.array_equal(gap[common] == 0, ta[common]), "第十与第十一名并列标志不符")

    masks = dict(**groups, common=common, fixed_endpoints=kept, outside=common & ~kept,
                 unmatched=common & ~matched, excluded_pairs=common & matched & ~kept)
    masks.update({f"gap_q{i}": q == i for i in range(1, 5)})
    rows = []
    for name, mask in masks.items():
        use = mask & common
        rows.append(dict(
            group=name, targets=int(mask.sum()), r0=int((r[mask] == 0).sum()),
            partial=int(groups["partial"][mask].sum()), r10=int((r[mask] == 10).sum()),
            abnormal_rate=mean(r[mask] > 0), abnormal_combinations=int(r[mask].sum()),
            oo_lists=int(va[mask].sum()), os_lists=int(vb[mask].sum()),
            oo_lds_valid=int(np.isfinite(x[mask]).sum()), os_lds_valid=int(np.isfinite(y[mask]).sum()),
            common=int(use.sum()), oo_lds=mean(x[use]), os_lds=mean(y[use]),
            delta_lds=mean(y[use] - x[use]),
            boundary_tied=int((ta[use] | tb[use]).sum()) if use.any() else None,
            changed=int((replaced[use] > 0).sum()) if use.any() else None,
            replacements=int(replaced[use].sum()) if use.any() else None,
            mean_replaced=mean(replaced[use]),
            lost_top5=int(drop5[use].sum()) if use.any() else None,
            targets_lost_top5=int((drop5[use] > 0).sum()) if use.any() else None,
            gap_min=float(gap[use].min()) if use.any() else None,
            gap_max=float(gap[use].max()) if use.any() else None))
    write_rows(out / "coverage.csv", rows)
    np.savez(out / "coverage.npz", target_id=ids, r=r, matched=matched, fixed=kept, oo_lds=x,
             os_lds=y, oo_list=a, os_list=b, replaced=replaced, lost_top5=drop5, gap=gap, quartile=q)
    return dict(lds=audit, r_histogram=np.bincount(r, minlength=11).tolist(),
                abnormal_combinations=int(r.sum()), initial_pairs=int(matched.sum() // 2),
                fixed_pairs=len(pairs), unmatched=int((~matched).sum()), gap_cutpoints=cuts.tolist(),
                cutpoints_in_lower_group=True, pairs_sha256=pin["pairs_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    dest = parser.parse_args().out
    dest.mkdir(parents=True, exist_ok=False)
    print(json.dumps(build(dest), indent=2, allow_nan=False))
