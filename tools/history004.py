"""第 004 轮。核验历史分母，用同一口径汇总 OS 和 SS 的三次 512 维投影。"""
import argparse
from itertools import combinations
import json
from pathlib import Path
import time

import numpy as np

from bind003 import CHECKS
from capture002 import array_hash
from coverage003 import read_arm
from diagnose_lds import check, digest, norm_ranks
from factorial002 import fixed_pairs, overlap
from replay003 import evaluate
from summarize_001 import read, table
from swap import mean, pair_stats, sums
from verify002 import METHODS


CHECKS_003 = "08cab8ddf33170b508681552dfcee9654d3f4c363993586de61b3a866ea356e5"
SEED_PAIRS = tuple(combinations(range(3), 2))


def distribution(x):
    return dict(mean=mean(x), median=float(np.median(x)) if x.size else None,
                p90=float(np.quantile(x, .9)) if x.size else None)


def repeat3(results, r):
    """入选频次在每个目标内数训练 ID。名单与 LDS 分别取三种子交集。"""
    r = np.asarray(r)
    check(len(results) == 3 and r.ndim == 1 and r.dtype.kind in "iu"
          and np.all((0 <= r) & (r <= 10)), "需要三个投影及逐目标异常数")
    lists = np.stack([x["lists"] for x in results])
    valid = np.stack([x["valid"] for x in results])
    rho = np.stack([x["rho"] for x in results])
    check(lists.shape == (3, len(r), 10) and lists.dtype.kind in "iu"
          and valid.shape == rho.shape == (3, len(r)) and valid.dtype.kind == "b",
          "名单、分数或异常数未对齐")
    check((lists[valid] >= 0).all() and
          (np.diff(np.sort(lists[valid], axis=1), axis=1) > 0).all(), "无效或重复的训练 ID")

    summary = {}
    for name, mask in (("all", np.ones(len(r), bool)), ("r0", r == 0)):
        a = lists[:, mask & valid.all(0)]
        b = rho[:, mask & np.isfinite(rho).all(0)]
        n = a.shape[1]
        distance = np.stack([10 - overlap(a[i], a[j]) for i, j in SEED_PAIRS])
        delta = np.stack([abs(b[i] - b[j]) for i, j in SEED_PAIRS])
        # 每个目标 30 个位置，记恰好出现 1、2、3 次的图像数，不跨目标合并。
        freq = np.zeros(4, dtype=int)
        for triple in a.transpose(1, 0, 2):
            counts = np.unique(triple, return_counts=True)[1]
            freq += np.bincount(counts, minlength=4)
        check(freq @ np.arange(4) == 30*n and freq[2] + 3*freq[3] == (10-distance).sum(),
              "入选频次与交集不一致")
        pairs, directions = [], []
        for h, (i, j) in enumerate(SEED_PAIRS):
            d = distance[h]
            pairs.append(dict(seeds=[i, j], same=int((d == 0).sum()), replacements=int(d.sum()),
                              mean_replaced=mean(d), lds_abs=distribution(delta[h])))
            for s, t in ((i, j), (j, i)):
                gone = ~(a[s, :, :5, None] == a[t, :, None, :]).any(axis=2)
                directions.append(dict(source=s, other=t, targets=n, lost_top5=int(gone.sum()),
                                       mean_lost_top5=mean(gone.sum(1)),
                                       targets_lost_top5=int(gone.any(1).sum()),
                                       rate_lost_top5=mean(gone.any(1)),
                                       lost_first=int(gone[:, 0].sum()),
                                       rate_lost_first=mean(gone[:, 0])))
        summary[name] = dict(targets=int(mask.sum()), lists=n, lds_valid=b.shape[1],
                             lds_means=[mean(v) for v in b],
                             pairwise_distinct=int((distance > 0).all(0).sum()),
                             all_same=int((distance == 0).all(0).sum()),
                             selected_once_twice_thrice=freq[1:].tolist(),
                             replacements=int(distance.sum()), mean_replaced=mean(distance.mean(0)),
                             lds_abs=distribution(delta.mean(0)), pairs=pairs, directions=directions)
    return summary


def pair_audit(data, old, oo_rho, os_rho):
    """复算 001 全部五法的 D 有效性，并按当时标记拆分 111 对，不重新匹配。"""
    src, frozen = Path("runs/diag01/swap/pairs.csv"), Path("runs/verify002/pairs.npy")
    check(digest(src) == old["pairs"]["source_sha256"]
          and digest(frozen) == old["pairs"]["npy_sha256"], "配对来源改变")
    rows = table(src)
    base = [row for row in rows if row["method"] == "cosine"]
    pair_ids = np.array([[int(row["i"]), int(row["j"])] for row in base])
    keep = np.array([row["common"] == "1" for row in base])
    check(pair_ids.shape == (111, 2) and keep.sum() == 105 and
          np.array_equal(pair_ids[keep], np.load(frozen, allow_pickle=False)), "旧配对已变")
    ij = fixed_pairs(data["target_id"], pair_ids)
    check(np.all(data["label"][ij[:, 0]] == data["label"][ij[:, 1]]), "跨类配对")
    y = norm_ranks(data["truth"])[0]
    reasons, flags = {}, {}
    for method in METHODS:
        path = Path("runs/expanded01") / method / "cache.npz"
        check(digest(path) == old["caches"]["expanded01"][method]["cache_sha256"], method)
        with np.load(path, allow_pickle=False) as z:
            check(all(array_hash(z[k]) == v for k, v in old["metadata_sha256"].items()),
                  f"第 001 轮元数据不符 {method}")
            score = z["score"]
            bad = z["grad_nonfinite_count"] > 0 if "grad_nonfinite_count" in z else None
        pred = sums(score, data["indices"])
        pred[:, ~np.isfinite(score).all(0)] = np.nan
        p = norm_ranks(pred)[0]
        d = pair_stats(y, p, ij)["D"]
        records = [row for row in rows if row["method"] == method]
        check([(int(row["i"]), int(row["j"])) for row in records] == list(map(tuple, pair_ids))
              and np.allclose(d, [float(row["D"]) for row in records], equal_nan=True,
                              rtol=0, atol=1e-12), "旧交换结果或顺序改变 " + method)
        invalid = ~np.isfinite((y * p).sum(0))[ij]
        check(np.array_equal(invalid.any(1), ~np.isfinite(d)), "失效端点与配对不符")
        flags[method] = invalid
        reasons[method] = dict(
            invalid_pairs=int(invalid.any(1).sum()), invalid_endpoints=int(invalid.sum()),
            single_endpoint=int((invalid.sum(1) == 1).sum()), both_endpoints=int(invalid.all(1).sum()),
            zero_scores=int((score == 0).all(0)[ij][invalid].sum()),
            constant_prediction=int((np.ptp(pred, axis=0) == 0)[ij][invalid].sum()),
            constant_truth=int((np.ptp(data["truth"], axis=0) == 0)[ij][invalid].sum()),
            nonfinite_gradient=int(bad[ij][invalid].sum()) if bad is not None else None)
    check(np.array_equal(keep, ~np.logical_or.reduce(list(flags.values())).any(1)), "五法分母")
    result = dict(reasons=reasons)
    for key, subset in (("original", ij), ("fixed", ij[keep]), ("excluded", ij[~keep])):
        a, b = oo_rho[subset], os_rho[subset]
        valid = np.isfinite(a).all(1) & np.isfinite(b).all(1)
        result[key] = dict(pairs=len(subset), valid_pairs=int(valid.sum()),
                           valid_endpoints=int(valid.sum()*2), oo=mean(a[valid]), os=mean(b[valid]),
                           delta_lds=mean(b[valid] - a[valid]))
    return result, dict(pair_ids=pair_ids, keep=keep, **flags)


def read_projection(seed, checks, oo, os):
    """003 的 mix 缓存未单列标签或真值，从受哈希约束的原采集和 002 元数据复算。"""
    name = f"A{seed}"
    folder = Path("runs/capture003") / name
    path, mixed = folder / "cache.npz", Path("runs/final003") / f"mix_{name}.npz"
    record = read(folder / "run.json")
    check(record == checks["runs"][name]["capture"] and record["name"] == name
          and record["projection"]["proj_seed"] == seed and record["projection"]["proj_dim"] == 512
          and record["inputs"] == checks["inputs"]["metadata_sha256"]
          and digest(path) == record["cache_sha256"], "003 投影种子、元数据或缓存 " + name)
    with np.load(path, allow_pickle=False) as z, np.load(mixed, allow_pickle=False) as mix:
        check(np.array_equal(z["target_id"], oo["target_id"])
              and np.array_equal(mix["target_id"], oo["target_id"])
              and np.array_equal(z["train_id"], oo["train_id"])
              and np.array_equal(mix["r"], oo["grad_nonfinite_count"])
              and np.array_equal(z["OO_flags"][:, :, :2], oo["test_flags"])
              and np.array_equal(z["OS_flags"][:, :, :2], os["test_flags"]), "ID 或异常标记不符")
        for arm, source in (("OO", oo), ("OS", os)):
            if seed and arm == "OO":
                continue
            result = evaluate(z[arm + "_score"], source)
            check(all(np.array_equal(mix[arm + "_" + k], v, equal_nan=True)
                      for k, v in result.items()), f"{name} {arm} 混合缓存不符")
            if not seed:
                check(np.array_equal(result["score"], source["score"]), f"A0 {arm} 与 002 不符")
    return result, dict(capture=record["cache_sha256"], mix=digest(mixed))


def historical(out: Path):
    path = Path("reports/003/checks.json")
    check(digest(path) == CHECKS_003 and digest(Path("reports/002/checks.json")) == CHECKS,
          "002 或 003 摘要有变")
    checks = read(path)
    prev = read(Path("reports/002/checks.json"))
    check(checks["inputs"]["metadata_sha256"] == prev["previous"]["metadata_sha256"],
          "002 和 003 元数据不一致")
    oo, os = (read_arm(arm, prev) for arm in ("OO", "OS"))
    results, caches = zip(*(read_projection(i, checks, oo, os) for i in range(3)))
    r = oo["grad_nonfinite_count"]
    a = evaluate(oo["score"], oo)["rho"]
    rho = np.stack([x["rho"] for x in results])
    pairs, detail = pair_audit(oo, prev["previous"], a, rho[0])
    np.savez(out / "history004.npz", target_id=oo["target_id"], r=r, oo_lds=a, os_lds=rho,
             os_lists=np.stack([x["lists"] for x in results]),
             lds_abs=np.stack([abs(rho[i] - rho[j]) for i, j in SEED_PAIRS]), **detail)
    return dict(os=repeat3(results, r), pairs=pairs, checks_003_sha256=CHECKS_003, caches=list(caches))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    dest = parser.parse_args().out
    start = time.monotonic()
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "history.json").write_bytes(
        (json.dumps(historical(dest), indent=2, allow_nan=False, sort_keys=True) + "\n").encode())
    print(f"历史核验 {time.monotonic() - start:.3f} 秒")
