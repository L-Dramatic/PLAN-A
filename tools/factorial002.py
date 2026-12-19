"""第 002 轮四组审计。只读既有探索缓存，分开计算覆盖、分数与名单。"""
import json
from collections import Counter
from pathlib import Path

import numpy as np

from diagnose_lds import check, digest, norm_ranks
from swap import mean, pair_stats, sums, write_rows


ARMS = ("OO", "SO", "OS", "SS")
# 变化均为后者减前者。旧版核对亦按旧到新的方向。
COMPARISONS = (("OO", "SO"), ("OO", "OS"), ("OO", "SS"), ("OO", "repeat"),
               ("old_OO", "OO"), ("old_SS", "SS"))


def topk(score, train_id, train_label, label, *, same=True, k=10):
    """返回有序训练 ID、有效掩码和边界并列掩码。无定义时不选样。"""
    x, ids, tl, ql = map(np.asarray, (score, train_id, train_label, label))
    check(x.shape == (ids.size, ql.size) and ids.shape == tl.shape == (ids.size,)
          and ql.ndim == 1 and k > 0, "名单的形状或 k 异常")
    check(ids.dtype.kind in "iu" and np.all(ids >= 0) and np.unique(ids).size == ids.size,
          "训练 ID 不是唯一的非负整数")
    result = np.full((len(ql), k), -1, dtype=np.int64)
    tied = np.zeros(len(ql), dtype=bool)
    ordered = np.argsort(ids)
    for j, c in enumerate(ql):
        rows = ordered[tl[ordered] == c] if same else ordered
        v = x[rows, j].astype(np.float64)
        if len(v) < k or not np.isfinite(v).all() or np.all(v == v[0]):
            continue
        # 先按 ID 升序排列，稳定降序排序在同分时保留该顺序。
        order = np.argsort(-v, kind="stable")
        result[j] = ids[rows[order[:k]]]
        tied[j] = len(v) > k and v[order[k - 1]] == v[order[k]]
    return result, result[:, 0] >= 0, tied


def overlap(ids_a, ids_b):
    """每行对应两份已定义的名单，按集合而非位置计数。"""
    a, b = np.asarray(ids_a), np.asarray(ids_b)
    check(a.ndim == 2 and a.shape == b.shape and (a >= 0).all() and (b >= 0).all(),
          "名单必须等长且有效")
    return (a[:, :, None] == b[:, None, :]).any(axis=2).sum(axis=1)


def fixed_pairs(ids, pair_ids):
    """将 001 的有向端点 ID 映射至列号，保留原配及顺序。"""
    idx = {v: i for i, v in enumerate(ids)}
    check(len(idx) == len(ids) and pair_ids.ndim == 2 and pair_ids.shape[1] == 2,
          "固定端点格式错误")
    check(np.unique(pair_ids).size == pair_ids.size and np.isin(pair_ids, ids).all(),
          "端点重复或缺失")
    return np.array([idx[i] for i in pair_ids.flat], dtype=int).reshape(pair_ids.shape)


def strata(bad, m):
    check(np.all((bad >= 0) & (bad <= m)), "测试梯度异常计数越界")
    return dict(all=np.ones(len(bad), bool), zero=bad == 0,
                partial=(bad > 0) & (bad < m), all_models=bad == m)


def effects(x):
    """只对事先取交集后的差值汇总，不将空组补零。"""
    check(np.isfinite(x).all(), "差值分母含无效列")
    return dict(n=len(x), mean=mean(x), mean_abs=mean(abs(x)),
                p90_abs=float(np.quantile(abs(x), .9)) if len(x) else None)


def transitions(a, b, mask):
    recovered = mask & ~np.isfinite(a) & np.isfinite(b)
    lost = mask & np.isfinite(a) & ~np.isfinite(b)
    return dict(recovered=int(recovered.sum()), recovered_mean=mean(b[recovered]),
                lost=int(lost.sum()), lost_mean=mean(a[lost]))


def evaluate(data, pairs, y):
    score = data["score"]
    with np.errstate(invalid="ignore", over="ignore"):
        pred = sums(score, data["indices"])
    bad_score = ~np.isfinite(score).all(axis=0)
    bad_sum = ~np.isfinite(pred).all(axis=0)
    flags = {
        "truth_constant": np.all(data["truth"] == data["truth"][0], axis=0)
                          & np.isfinite(data["truth"]).all(axis=0),
        "zero_score": np.all(score == 0, axis=0),
        "sum_constant": np.all(pred == pred[0], axis=0) & ~bad_sum,
        "bad_truth": ~np.isfinite(data["truth"]).all(axis=0),
        "bad_score": bad_score,
        "bad_sum": bad_sum,
    }
    pred[:, bad_score] = np.nan
    p = norm_ranks(pred)[0]
    rho = np.clip((y * p).sum(axis=0), -1., 1.)
    valid = np.isfinite(rho)
    # 原因组合互斥，单项计数可以重叠，特别是恒定真值与零归因。
    counts = Counter("+".join(k for k in flags if flags[k][i]) or "valid"
                     for i in range(len(rho)))
    check(counts["valid"] == int(valid.sum()), "无效列原因未覆盖")
    official = data["official_lds"]
    both = valid & np.isfinite(official)
    audit = dict(n=len(rho), valid=int(valid.sum()), intersections=dict(counts),
                 **{k: int(v.sum()) for k, v in flags.items()},
                 official_valid=int(np.isfinite(official).sum()),
                 official_status_disagreements=int((valid != np.isfinite(official)).sum()),
                 official_paired=int(both.sum()),
                 max_lds_error=float(abs(rho[both] - official[both]).max()) if both.any() else None)
    return rho, pair_stats(y, p, pairs), audit


def read_inputs(root, m):
    paths = {a: root / f"{m}_{a}" / "cache.npz" for a in (*ARMS, "repeat")}
    for arm, folder in (("old_OO", "expanded01"), ("old_SS", "stable01")):
        paths[arm] = Path("runs") / folder / f"trained_{m}" / "cache.npz"
    data = {}
    shared = ("target_id", "label", "group", "train_id", "train_label", "margin",
              "runner_up", "indices", "truth", "explore")
    for name, path in paths.items():
        with np.load(path, allow_pickle=False) as f:
            check(f["explore"].shape == (299,) and (f["explore"] == 1).all(),
                  "只允许原 299 个探索目标")
            d = {k: f[k] for k in (*shared, "score", "official_lds", "grad_nonfinite_count")}
        check(d["score"].shape == (5000, 299) and d["truth"].shape == (50, 299)
              and d["indices"].shape == (50, 2500) and d["grad_nonfinite_count"].shape
              == d["official_lds"].shape == (299,), f"{name} 形状错误")
        if data:
            for k in shared:
                check(np.array_equal(data["OO"][k], d[k]), f"{name} 未对齐 {k}")
        data[name] = d
    return data, {k: digest(p) for k, p in paths.items()}


def score_rows(m, data, pairs, masks):
    y = norm_ranks(data["OO"]["truth"])[0]
    rho, stats, audits = {}, {}, {}
    for a, d in data.items():
        rho[a], stats[a], audits[a] = evaluate(d, pairs, y)
    common = np.logical_and.reduce([np.isfinite(rho[a]) for a in ARMS])
    pair_masks = strata(data["OO"]["grad_nonfinite_count"][pairs].max(axis=1), m)
    rows = []
    for group, mask in masks.items():
        group_pairs = pair_masks[group]
        for name in (*ARMS, "interaction", "repeat", "old_OO", "old_SS"):
            # 四组固定交集。旧版/重复仅作核验，另用各自两组共同有效列。
            reference, new = ("OO", name)
            if name in ("old_OO", "old_SS"):
                reference, new = name, name[4:]
            use = common if name in (*ARMS, "interaction") else (
                np.isfinite(rho[reference]) & np.isfinite(rho[new]))
            kept = use & mask
            pp = group_pairs & use[pairs].all(axis=1)
            row = dict(m=m, arm=name, stratum=group, targets=int(mask.sum()),
                       valid=None, valid_mean=None, recovered=None, recovered_mean=None,
                       lost=None, lost_mean=None, common_mean=None, contrast=None,
                       included_pairs=int(pp.sum()), excluded_pairs=int(group_pairs.sum()-pp.sum()),
                       pair_own=None, pair_swap=None, D=None, negative_D=None)
            if name == "interaction":
                row["contrast"] = "SS-SO-OS+OO"
                delta = rho["SS"] - rho["SO"] - rho["OS"] + rho["OO"]
                change = (stats["SS"]["D"] - stats["SO"]["D"]
                          - stats["OS"]["D"] + stats["OO"]["D"])
            else:
                s = stats[name]
                delta = rho[new] - rho[reference]
                change = stats[new]["D"] - stats[reference]["D"]
                row.update(valid=int(np.isfinite(rho[name][mask]).sum()),
                           valid_mean=mean(rho[name][mask]), common_mean=mean(rho[name][kept]),
                           contrast=new + "-" + reference, pair_own=mean(s["own"][pp]),
                           pair_swap=mean(s["swap"][pp]), D=mean(s["D"][pp]),
                           negative_D=int((s["D"][pp] < -1e-12).sum()),
                           **transitions(rho[reference], rho[new], mask))
            row.update({"delta_" + k: v for k, v in effects(delta[kept]).items()})
            row.update({"delta_D_" + k: v for k, v in effects(change[pp]).items()})
            rows.append(row)
    return rows, rho, common, audits


def list_rows(m, data, masks, rho, common):
    """提供名单两组分母、四组分母，以及与相应 LDS 分母再取交集的结果。"""
    for same in (True, False):
        lists = {a: topk(d["score"], d["train_id"], d["train_label"], d["label"], same=same)
                 for a, d in data.items()}
        all_valid = np.logical_and.reduce([lists[a][1] for a in ARMS])
        all_tied = np.logical_or.reduce([lists[a][2] for a in ARMS])
        for a, b in COMPARISONS:
            x, vx, tx = lists[a]
            y, vy, ty = lists[b]
            both = vx & vy
            lds = np.isfinite(rho[a]) & np.isfinite(rho[b])
            change = np.full(len(x), -1)
            change[both] = x.shape[1] - overlap(x[both], y[both])
            for group, mask in masks.items():
                for denominator, keep, ties in (
                    ("both", both, tx | ty),
                    ("both_lds", both & lds, tx | ty),
                    ("four", both & all_valid, tx | ty | all_tied),
                    ("four_lds", both & all_valid & common & lds, tx | ty | all_tied),
                ):
                    selected = keep & mask
                    row = dict(m=m, scope="same" if same else "global", before=a, after=b,
                               stratum=group, denominator=denominator, targets=int(mask.sum()),
                               valid_before=int((vx & mask).sum()), valid_after=int((vy & mask).sum()),
                               recovered=int((~vx & vy & mask).sum()), lost=int((vx & ~vy & mask).sum()),
                               tied_before=int((tx & mask).sum()), tied_after=int((ty & mask).sum()),
                               excluded_ties=int((selected & ties).sum()))
                    for key, valid in (("", selected), ("untied_", selected & ~ties)):
                        n = int(valid.sum())
                        v = change[valid]
                        row.update({key + "n": n, key + "changed": int((v > 0).sum()),
                                    key + "mean": mean(v),
                                    key + "median": float(np.median(v)) if n else None,
                                    key + "p90": float(np.quantile(v, .9)) if n else None})
                    yield row


def score_changes(data):
    result = {}
    for a, b in COMPARISONS:
        x, y = data[a]["score"], data[b]["score"]
        finite = np.isfinite(x) & np.isfinite(y)
        dv = abs(y[finite].astype(float) - x[finite].astype(float))
        result[b + "-" + a] = dict(
            equal=bool(np.array_equal(x, y, equal_nan=True)),
            changed_finite_elements=int(np.count_nonzero(dv)), finite_elements=len(dv),
            nonfinite_status_changes=int((np.isfinite(x) != np.isfinite(y)).sum()),
            mean_abs=mean(dv), max_abs=float(dv.max()) if len(dv) else None)
    return result


def analyze(root, pair_ids, out):
    check(out.is_dir() and not any(out.iterdir()), "请指定新的空目录")
    rows, selections = [], []
    details = {}
    check(pair_ids.shape == (105, 2), "配对应为锁定的 105 对")
    for m in (1, 10):
        data, hashes = read_inputs(root, m)
        oo = data["OO"]
        pairs = fixed_pairs(oo["target_id"], pair_ids)
        check(np.all(oo["label"][pairs[:, 0]] == oo["label"][pairs[:, 1]]), "跨类配对")
        masks = strata(oo["grad_nonfinite_count"], m)
        score_table, rho, common, audits = score_rows(m, data, pairs, masks)
        rows.extend(score_table)
        selections.extend(list_rows(m, data, masks, rho, common))
        details[str(m)] = dict(cache_sha256=hashes, coverage=audits,
                               score_differences=score_changes(data))
    write_rows(out / "summary.csv", rows)
    write_rows(out / "topk.csv", selections)
    (out / "checks.json").write_bytes(
        (json.dumps(details, sort_keys=True, allow_nan=False, indent=2) + "\n").encode())
    return details
