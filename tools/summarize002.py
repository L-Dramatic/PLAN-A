"""冻结 001 的配对，校验 002 的采集记录并从本地缓存导出汇总。"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

import factorial002
import feature002
from capture002 import ARMS, FIELDS, array_hash
from capture_dattri import check, digest
from summarize_001 import read
from swap import sums, write_rows

PAIR_HASH = "b403555132fc76bccf8582feb6351e18697d9671cc72fd656b599db8e91b6d8d"


def historical_difference(root, m):
    """比对两个批形状下相同探索列的子集排序，只读旧缓存。"""
    with np.load(Path("runs/expanded01") / f"trained_{m}/cache.npz") as old, \
            np.load(root / f"{m}_OO/cache.npz") as new:
        check(np.array_equal(old["target_id"], new["target_id"]), "历史 ID 不同")
        check(np.array_equal(old["indices"], new["indices"]), "历史子集不同")
        before = sums(old["score"], old["indices"])
        after = sums(new["score"], new["indices"])
        shift = abs(rankdata(before, axis=0) - rankdata(after, axis=0))
        changed = (shift > 0).any(axis=0)
        return dict(columns_with_rank_changes=int(changed.sum()), max_rank_shift=float(shift.max()),
                    changed_ranks=int((shift > 0).sum()),
                    max_subset_sum_abs_diff=float(abs(before-after).max()),
                    test_gradient_counts_equal=bool(np.array_equal(old["grad_nonfinite_count"],
                                                                    new["grad_nonfinite_count"])))


def inspect_runs(root, previous):
    protocol = read(root / "protocol.json")
    check(protocol["inputs"] == previous["metadata_sha256"], "001 缓存与 002 不一致")
    check(protocol["refs"] == previous["references"]["checkpoints_sha256"], "模型改变")
    check(protocol["eval"] and protocol["run_seed"] == protocol["regularization"] == 0 and
          protocol["dtype"] == "float32" and protocol["dattri_commit"] == previous["dattri_commit"],
          "协议改变")
    records, rows, comparisons = {}, [], {}
    for m in (1, 10):
        qs, flags = {}, {}
        for arm in ARMS:
            name = f"{m}_{arm}"
            run = read(root/name/"run.json")
            path = root/name/"cache.npz"
            check(run["m"] == m and run["arm"] == arm and run["projection"] == previous["projection"]
                  and run["train_batch"] == [500, 1, 28, 28] and run["test_batch"] == [299, 1, 28, 28]
                  and digest(path) == run["cache_sha256"], name + " 运行记录不符")
            with np.load(path, allow_pickle=False) as f:
                for k in FIELDS:
                    check(array_hash(f[k]) == protocol["inputs"][k], name + " 元数据错位 " + k)
                tr, te = f["train_flags"], f["test_flags"]
                q, avg = f["q"], f["aggregate_q"]
                check(q.shape == (m, 5000) and avg.shape == (5000,) and np.isfinite(q).all()
                      and array_hash(q) == run["q_sha256"] and array_hash(avg) == run["aggregate_q_sha256"],
                      "Q 记录不一致")
                check(np.array_equal(te[:, :, 0].sum(axis=0), f["grad_nonfinite_count"]),
                      "测试非有限计数不一致")
                check(np.array_equal((q == 0).all(axis=0), avg == 0), "聚合零行不符")
                qs[arm] = (q, avg)
                flags[arm] = (tr, te)
                counts = dict(train_nonfinite=tr[:, :, 0], train_zero=tr[:, :, 1],
                              test_nonfinite=te[:, :, 0], test_zero=te[:, :, 1],
                              q_zero=q == 0, q_zero_nonfinite=(q == 0) & tr[:, :, 0])
                for key, arr in counts.items():
                    check(np.array_equal(arr.sum(axis=1), run[key]), name + " 计数不一致 " + key)
                for j in range(m):
                    rows.append(dict(m=m, arm=arm, model=j,
                                     **{key: run[key][j] for key in counts},
                                     ensemble_q_zero=run["aggregate_q_zero"]))
            records[name] = {k: run[k] for k in ("q_sha256", "aggregate_q_sha256", "aggregate_q_zero",
                                                  "cache_sha256", "valid", "elapsed_s")}
        for arm in ARMS:
            check(all(np.array_equal(a, b) for a, b in zip(qs["OO"], qs[arm])), "Q 随组别改变")
            train, test = flags[arm]
            check(np.array_equal(train, flags["SO" if arm in ("SO", "SS") else "OO"][0])
                  and np.array_equal(test, flags["OS" if arm in ("OS", "SS") else "OO"][1]),
                  "开关间梯度异常标记不一致")
        q, avg = qs["OO"]
        comparisons[str(m)] = dict(oo_vs_001=historical_difference(root, m),
                                   any_zero_q_rows=int((q == 0).any(axis=0).sum()),
                                   some_zero_but_positive_avg=int(((q == 0).any(axis=0) & (avg > 0)).sum()))
    records["feature_cos_10"] = read(root/"feature_cos_10/run.json")
    return dict(protocol=protocol, runs=records, q_equal=True, flags_consistent=True,
                comparisons=comparisons), rows


def summarize(root, verified, out):
    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=False)
    previous = read(verified/"checks.json")
    pair_ids = np.load(verified/"pairs.npy", allow_pickle=False)
    check(digest(verified/"pairs.npy") == previous["pairs"]["npy_sha256"] and
          array_hash(pair_ids) == previous["pairs"]["pairs_sha256"] == PAIR_HASH, "配对摘要不符")
    audit, gradients = inspect_runs(root, previous)
    for folder in ("factorial", "feature"):
        (out/folder).mkdir()
    scores = factorial002.analyze(root, pair_ids, out/"factorial")
    methods = feature002.analyze(root, pair_ids, out/"feature")
    for m, details in scores.items():
        for arm in ("old_OO", "old_SS"):
            path = "expanded01" if arm == "old_OO" else "stable01"
            check(details["cache_sha256"][arm] == previous["caches"][path]["trained_"+m]["cache_sha256"],
                  "历史输入发生变化")
    public = out/"public"
    public.mkdir()
    write_rows(public/"gradients.csv", gradients)
    for folder, files in (("factorial", ["summary.csv", "topk.csv"]),
                          ("feature", ["methods.csv", "overlap.csv"])):
        for name in files:
            (public/name).write_bytes((out/folder/name).read_bytes())
    report = dict(previous=previous, capture=audit, factorial=scores, methods=methods,
                  csv_sha256={f.name:digest(f) for f in public.glob("*.csv")})
    (public/"checks.json").write_bytes(
        (json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)+"\n").encode())
    print(f"summary {time.monotonic()-start:.3f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "verified", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    cfg = parser.parse_args()
    summarize(cfg.root, cfg.verified, cfg.out)
