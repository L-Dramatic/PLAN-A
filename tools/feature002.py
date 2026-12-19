"""第 002 轮的固定对比较。分数用全部训练行，只有选样限制标签。"""
import json
from itertools import combinations

import numpy as np

from class_offsets import centered
from diagnose_lds import check, digest
from factorial002 import fixed_pairs, overlap, topk
from swap import mean, pair_stats, standardized, sums, write_rows


METHODS = ("10_OO", "10_SS", "feature_cos_10")
FIELDS = ("train_id", "train_label", "target_id", "label", "group", "margin",
          "runner_up", "indices", "truth", "explore")


def fixed_columns(data, pair_ids):
    """把不可重配的真实 ID 映射到探索列，不能直接用 ID 作为缓存下标。"""
    ids = data["target_id"]
    check(pair_ids.size > 0, "需要有序端点对")
    check(data["explore"].shape == ids.shape and (data["explore"] == 1).all(), "只允许探索缓存")
    pos = fixed_pairs(ids, pair_ids).ravel()
    check(np.array_equal(data["label"][pos[::2]], data["label"][pos[1::2]]), "同标签配对被改变")
    check(len(np.unique(data["group"][pos])) == len(pos), "同一原图组被复用")
    return pos


def offsets(a, tl, indices):
    """每列每子集的原始和减中心化和，应等于各类计数与类均值的内积。"""
    b = centered(a, tl)
    classes = np.unique(tl)
    counts = np.column_stack([(tl[indices] == c).sum(axis=1) for c in classes])
    class_mean = np.stack([a[tl == c].mean(axis=0, dtype=np.float64) for c in classes])
    raw, shifted = sums(a, indices), sums(b, indices)
    residual = np.abs(raw - shifted - counts @ class_mean)
    return b, raw, shifted, residual


def score_summary(stats, keep):
    return {key: mean(stats[key][keep]) for key in ("own", "swap", "D")}


def list_summary(left, right, i, j):
    """仅把可定义的集合用于重合统计，不以名单次序判断删除集相同。"""
    a, va, ta = left
    b, vb, tb = right
    valid = va[i] & vb[j]
    x, y = a[i[valid]], b[j[valid]]
    k = a.shape[1]
    shared = overlap(x, y) if len(x) else np.empty(0, dtype=int)
    equal = np.zeros(len(i), dtype=bool)
    equal[valid] = shared == k
    row = dict(total=len(i), valid=len(x), boundary_tied=int((valid & (ta[i] | tb[j])).sum()),
               mean_shared=mean(shared), median_shared=float(np.median(shared)) if len(x) else None,
               same_set=int(equal.sum()), same_order=int((x == y).all(axis=1).sum()),
               changed_set=int((shared < k).sum()))
    row.update({f"shared_{n}": int(count) for n, count in enumerate(
        np.bincount(shared, minlength=k + 1))})
    return row, equal


def compare(data, scores, pair_ids, k=10):
    pos = fixed_columns(data, pair_ids)
    pairs = np.arange(len(pos)).reshape(-1, 2)
    truth = standardized(data["truth"][:, pos])
    tl, train_ids = data["train_label"], data["train_id"]
    labels, runner = data["label"][pos], data["runner_up"][pos]
    same = runner[::2] == runner[1::2]
    strata = {"all": np.ones(len(pairs), dtype=bool),
              "same_runner": same, "different_runner": ~same}
    raw, adjusted, lists, centered_lists, errors = {}, {}, {}, {}, {}
    for name in METHODS:
        a = scores[name]
        check(a.shape == (len(tl), len(data["target_id"])), f"{name} 错位")
        a = a[:, pos].astype(np.float64)
        # 原分中任一行非有限，该列的 LDS 无定义。另一列不连带丢弃。
        a[:, ~np.isfinite(a).all(axis=0)] = np.nan
        b, p, q, residual = offsets(a, tl, data["indices"])
        raw[name] = pair_stats(truth, standardized(p), pairs)
        adjusted[name] = pair_stats(truth, standardized(q), pairs)
        lists[name] = topk(a, train_ids, tl, labels, k=k)
        centered_lists[name] = topk(b, train_ids, tl, labels, k=k)
        errors[name] = residual

    # 主比较用三种原始分数的共同有效完整对。中心化比较另锁原始和中心化六者的交集。
    common = np.logical_and.reduce([np.isfinite(s["D"]) for s in raw.values()])
    both = common & np.logical_and.reduce([np.isfinite(s["D"]) for s in adjusted.values()])
    checks = dict(locked_pairs=len(pairs), common_pairs=int(common.sum()),
                  centered_common_pairs=int(both.sum()), methods={},
                  H_other="未测", H_fixed_randomness="同一删除集合与相同训练随机性给出同一模型")
    for name in METHODS:
        error = errors[name][:, pairs[common].ravel()]
        check(np.isfinite(error).all() and (error < 1e-8).all(), "类别计数恒等式复核失败")
        checks["methods"][name] = dict(
            valid_raw_pairs=int(np.isfinite(raw[name]["D"]).sum()),
            identity_entries=error.size, max_abs_residual=float(error.max()) if error.size else None)

    methods, overlaps = [], []
    for stratum, mask in strata.items():
        keep, ck = mask & common, mask & both
        subset = pairs[keep]
        endpoints = subset.ravel()
        i, j = subset.T
        for name in METHODS:
            base = score_summary(raw[name], keep)
            before = score_summary(raw[name], ck)
            after = score_summary(adjusted[name], ck)
            a, b = lists[name], centered_lists[name]
            within, equal = list_summary(a, a, i, j)
            retained, unchanged = list_summary(a, b, endpoints, endpoints)
            overlaps.append(dict(stratum=stratum, unit="within_pair", left=name, right=name, **within))
            overlaps.append(dict(stratum=stratum, unit="before_after_center", left=name,
                                 right=name, **retained))
            d = raw[name]["D"][keep]
            same_d = d[equal]
            record = dict(stratum=stratum, method=name, locked_pairs=int(mask.sum()),
                          pairs=len(subset), excluded=int((mask & ~common).sum()), **base,
                          negative_D=int((d < -1e-12).sum()), center_pairs=int(ck.sum()),
                          center_valid_lists=retained["valid"], changed_sets=retained["changed_set"],
                          H_invariant_pairs=int(unchanged.reshape(-1, 2).all(axis=1).sum()),
                          H_zero_pairs=len(same_d), equal_set_D_mean=mean(same_d),
                          equal_set_D_min=float(same_d.min()) if len(same_d) else None,
                          equal_set_D_median=float(np.median(same_d)) if len(same_d) else None,
                          equal_set_D_max=float(same_d.max()) if len(same_d) else None)
            for key in base:
                record["before_" + key] = before[key]
                record["centered_" + key] = after[key]
                record["delta_" + key] = after[key] - before[key] if ck.any() else None
            methods.append(record)
        for left, right in combinations(METHODS, 2):
            row, _ = list_summary(lists[left], lists[right], endpoints, endpoints)
            overlaps.append(dict(stratum=stratum, unit="same_target", left=left, right=right, **row))
    return methods, overlaps, checks


def analyze(root, pair_ids, out):
    """读取本轮缓存，核对固定配对两端和三法对应的训练行，导出聚合结果。"""
    check(pair_ids.shape == (105, 2), "必须使用 001 的 105 对")
    data, scores, hashes = {}, {}, {}
    for name in METHODS:
        path = root / name / "cache.npz"
        hashes[name] = digest(path)
        meta = json.loads(path.with_name("run.json").read_text(encoding="utf8"))
        check(hashes[name] == meta["cache_sha256"], f"{name} 缓存与运行记录不一致")
        with np.load(path, allow_pickle=False) as f:
            check(f["explore"].shape == (299,) and (f["explore"] == 1).all(), "只允许 299 个探索目标")
            for field in FIELDS:
                x = f[field]
                check(np.array_equal(data.setdefault(field, x), x), f"{name} 与 10_OO 的 {field} 不同")
            scores[name] = f["score"]
    check(np.array_equal(data["train_id"], np.arange(5000)), "子集索引与训练行不一致")
    methods, overlaps, checks = compare(data, scores, pair_ids)
    checks["sha256"] = hashes
    out.mkdir(exist_ok=True, parents=True)
    check(not any(out.iterdir()), "汇总目录必须为空")
    write_rows(out / "methods.csv", methods)
    write_rows(out / "overlap.csv", overlaps)
    (out / "checks.json").write_bytes((json.dumps(checks, ensure_ascii=False, allow_nan=False,
                                                  indent=2, sort_keys=True) + "\n").encode("utf8"))
    return checks
