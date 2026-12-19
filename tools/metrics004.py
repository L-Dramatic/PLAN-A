"""第 004 轮。固定全部投影的共同分母，分别比较名单稳定性、个体差异与 LDS。"""
from itertools import combinations
from pathlib import Path

import numpy as np

from bind003 import CHECKS, PUBLIC, VERIFIED, check_targets
from capture002 import array_hash
from diagnose_lds import check, digest
from factorial002 import fixed_pairs, overlap
from summarize_001 import read, table
from swap import mean


METHODS = ("Joint", "Split", "Single", "Ridge")
SEEDS = (101, 102, 103, 104)
PAIRS = tuple(combinations(SEEDS, 2))


def pair_repeat(a, b, pairs):
    """在两次投影间比较同目标与互换目标的交集。输入配对为有效行号。"""
    a, b, p = map(np.asarray, (a, b, pairs))
    check(a.ndim == 2 and b.shape == a.shape and all(a.shape), "名单形状")
    for x in (a, b):
        check(x.dtype.kind in "iu" and (x >= 0).all()
              and not (np.diff(np.sort(x, axis=1), axis=1) == 0).any(), "训练 ID 无效或重复")
    check(p.ndim == 2 and p.shape[1] == 2 and len(p) and p.dtype.kind in "iu"
          and p.min() >= 0 and p.max() < len(a) and np.unique(p).size == p.size, "配对行号不合法")
    i, j = p.T
    same = (overlap(a[i], b[i]) + overlap(a[j], b[j])) / 2
    swap = (overlap(a[i], b[j]) + overlap(a[j], b[i])) / 2
    return same, swap, same - swap


def retained_pairs(columns, valid):
    """先排除端点不完整的对，再映射到压缩后的有效行号。"""
    keep = columns[valid[columns].all(axis=1)]
    return (np.cumsum(valid) - 1)[keep]


def locked_pairs(data):
    public = PUBLIC / "checks.json"
    check(digest(public) == CHECKS, "002 摘要改变")
    source = Path("runs/diag01/swap/pairs.csv")
    frozen = VERIFIED / "pairs.npy"
    old = read(public)["previous"]
    pin, expected = old["pairs"], old["metadata_sha256"]
    ids = data["target_id"]
    if "explore" in data:
        check_targets(ids, data["explore"], expected["target_id"])
    shapes = dict(target_id=(299,), train_id=(5000,), train_label=(5000,),
                  label=(299,), truth=(50, 299), indices=(50, 2500))
    for k, shape in shapes.items():
        check(data[k].shape == shape and array_hash(data[k]) == expected[k],
              f"002 元数据或顺序不符 {k}")
    check(digest(source) == pin["source_sha256"] and digest(frozen) == pin["npy_sha256"],
          "配对表来源有变")
    rows = [row for row in table(source) if row["method"] == "cosine"]
    original = np.array([(int(row["i"]), int(row["j"])) for row in rows], dtype="<i8")
    historical = np.load(frozen, allow_pickle=False)
    keep = [row["common"] == "1" for row in rows]
    check(original.shape == (111, 2) and historical.shape == (105, 2)
          and np.array_equal(original[keep], historical)
          and array_hash(historical) == pin["pairs_sha256"], "历史端点有变")
    columns = fixed_pairs(ids, original)
    check(np.array_equal(data["label"][columns[:, 0]], data["label"][columns[:, 1]]),
          "端点标签不一致")
    return {111: columns, 105: columns[keep]}


def decision(differences):
    """输入均为方法减 Split，顺序为更换数、LDS、同目标相对互换的交集差。"""
    result = {}
    for method in ("Joint", "Single", "Ridge"):
        values = differences.get(method, (None, None, None))
        d, lds, gap = values
        if None in values:
            flags = (None, None, None)
        elif method == "Ridge":
            flags = (d <= .25, lds >= -.01, gap >= -.25)
        else:
            flags = (d >= .5, lds <= .01, gap <= .25)
        result[method] = dict(delta_replaced=d, delta_lds=lds, delta_gap=gap,
                              list_ok=flags[0], lds_ok=flags[1], gap_ok=flags[2],
                              **{"pass": all(flags) if None not in flags else None})
    j, s, r = (v["pass"] for v in result.values())
    result["status"] = ("pending" if None in (j, s, r) else
                        "candidate" if j and s and not r else "stop")
    return result


def decide_both(groups):
    states = [groups[g]["decision"]["status"] if g in groups else "pending" for g in ("A", "B")]
    if "pending" in states:
        return "pending"
    return "candidate" if states == ["candidate", "candidate"] else "stop"


def scopes():
    yield "all", SEEDS, None
    for pair in PAIRS:
        yield "pair", pair, None
    for omitted in SEEDS:
        yield "omit", tuple(s for s in SEEDS if s != omitted), omitted


def projections(runs, valid, ok, cohorts):
    """每个种子对保留双向掉出。名单与 LDS 交集互不制约。"""
    lists = {s: runs[s]["lists"][valid] for s in SEEDS}
    distances, drops = [], []
    for s, t in PAIRS:
        a, b = lists[s], lists[t]
        distances.append(10 - overlap(a, b))
        drops.append([~(x[:, :5, None] == y[:, None, :]).any(axis=2) for x, y in ((a, b), (b, a))])
    values = dict(distance=np.stack(distances), drops=np.array(drops),
                  lds=np.stack([runs[s]["rho"][ok] for s in SEEDS]),
                  ties=np.stack([runs[s]["ties"][valid] for s in SEEDS]))
    for name, pairs in cohorts.items():
        values[f"pairs_{name}"] = (np.array([pair_repeat(lists[s], lists[t], pairs)
                                             for s, t in PAIRS]) if len(pairs)
                                   else np.empty((len(PAIRS), 3, 0)))
    return values


def drop_stats(drops):
    # 第二维是方向，正向为小编号到大编号。合并时同一目标的每个方向等权。
    stats = {}
    for prefix, x in (("forward_", drops[:, 0]), ("reverse_", drops[:, 1]), ("", drops)):
        stats[prefix + "drop5"] = mean(x.sum(axis=-1))
        stats[prefix + "any5_rate"] = mean(x.any(axis=-1))
        stats[prefix + "drop1_rate"] = mean(x[..., 0])
    stats["directed_comparisons"] = int(drops[..., 0].size)
    stats["total_drop5"] = int(drops.sum())
    stats["total_any5"] = int(drops.any(axis=-1).sum())
    stats["total_drop1"] = int(drops[..., 0].sum())
    stats["either_any5_rate"] = mean(drops.any(axis=(1, 3)))
    stats["either_drop1_rate"] = mean(drops[..., 0].any(axis=1))
    return stats


def extremes(delta):
    """公开目标（或配对）间的最大、最小差及方向数，不公开逐例名单。"""
    return dict(n=len(delta), minimum=float(delta.min()) if len(delta) else None,
                maximum=float(delta.max()) if len(delta) else None,
                negative=int((delta < 0).sum()), zero=int((delta == 0).sum()),
                positive=int((delta > 0).sum()))


def compare(group, comparison, subset, results, cohorts):
    # 所有六组对照与四次留一都锁定四种子共同分母，避免分母改变混淆方向。
    all_results = [results[m][s] for m in subset for s in SEEDS]
    valid = np.logical_and.reduce([x["valid"] for x in all_results])
    ok = np.logical_and.reduce([x["ok"] for x in all_results])
    positions = {k: retained_pairs(p, valid) for k, p in cohorts.items()}
    v = {m: projections(results[m], valid, ok, positions) for m in subset}
    local = dict(valid=valid, ok=ok, **{f"positions_{k}": p for k, p in positions.items()})
    rows, paired, differences, examples = [], [], {}, {}
    for method in subset:
        cur = v[method]
        local.update({method + "_" + k: a for k, a in cur.items()})
        base = v.get("Split")
        for scope, seeds, omitted in scopes():
            key = dict(group=group, comparison=comparison, method=method, scope=scope,
                       seeds=" ".join(map(str, seeds)), omitted=omitted)
            p = [i for i, (s, t) in enumerate(PAIRS) if s in seeds and t in seeds]
            s = [SEEDS.index(seed) for seed in seeds]
            # 先逐目标求六对（或子集）的均值，再在目标间平均。
            distance = cur["distance"][p].mean(axis=0)
            lds = cur["lds"][s].mean(axis=0)
            dx = distance - base["distance"][p].mean(axis=0) if base else np.empty(0)
            dy = lds - base["lds"][s].mean(axis=0) if base else np.empty(0)
            rows.append(dict(**key, seed_pairs=len(p), n_lists=int(valid.sum()), n_lds=int(ok.sum()),
                             tied_targets=int(cur["ties"][s].any(axis=0).sum()),
                             replaced=mean(distance), lds=mean(lds),
                             delta_replaced=mean(dx), delta_lds=mean(dy),
                             **drop_stats(cur["drops"][p])))
            for cohort, pairs in positions.items():
                field = f"pairs_{cohort}"
                same, swapped, gap = cur[field][p].mean(axis=0)
                delta = gap - base[field][p, 2].mean(axis=0) if base else np.empty(0)
                paired.append(dict(**key, cohort=cohort, n_pairs=len(pairs),
                                   excluded=cohort-len(pairs), same=mean(same), swap=mean(swapped),
                                   gap=mean(gap), delta_gap=mean(delta), negative=int((gap < 0).sum())))
                if scope == "all" and cohort == 111 and base:
                    differences[method] = (mean(dx), mean(dy), mean(delta))
                    examples[method] = dict(replaced=extremes(dx), lds=extremes(dy),
                                            gap=extremes(delta))
    return rows, paired, differences, examples, local


def metrics(group, results, cohorts):
    """缺少某一方案时保留仍完整的两方案对照，停止按全方案标准决策。"""
    check(group in ("A", "B") and set(results) <= set(METHODS), "模型组或方案名错误")
    missing, coverage = {}, {}
    for method in METHODS:
        runs = results.get(method, {})
        check(set(runs) <= set(SEEDS), "投影种子不符")
        absent = [s for s in SEEDS if runs.get(s) is None]
        if absent:
            missing[method] = absent
        coverage[method] = {}
        for s in SEEDS:
            x = runs.get(s)
            if x is None:
                continue
            valid, ok = x["valid"], x["ok"]
            check(x.get("seed", s) == s and x.get("method", method) == method
                  and x.get("group", group) == group, "投影运行与索引错配")
            check(x["lists"].shape == (len(valid), 10)
                  and valid.shape == ok.shape == x["rho"].shape == x["ties"].shape
                  and valid.dtype == ok.dtype == x["ties"].dtype == bool
                  and np.array_equal(np.isfinite(x["rho"]), ok), "名单或 LDS 有效性不符")
            coverage[method][str(s)] = dict(lists=int(valid.sum()), lds=int(ok.sum()),
                                            tied=int(x["ties"].sum()), mean_lds=mean(x["rho"][ok]))
    complete = [m for m in METHODS if m not in missing]
    sets = {"four": METHODS}
    if missing:
        sets = {m + "-Split": (m, "Split") for m in complete if m != "Split" and "Split" in complete}
        if "Split" not in complete:
            sets = {"-".join(pair): pair for pair in combinations(complete, 2)}
    rows, paired, examples, local = [], [], {}, {}
    diffs = {}
    for label, subset in sets.items():
        sr, pr, d, e, a = compare(group, label, subset, results, cohorts)
        rows.extend(sr)
        paired.extend(pr)
        diffs.update(d)
        examples.update(e)
        local.update({label + "_" + k: val for k, val in a.items()})
    checks = dict(coverage=coverage, missing=missing, decision=decision(diffs),
                  extremes_vs_split=examples, seed_pairs=[list(pair) for pair in PAIRS])
    return rows, paired, checks, local


def analyze(group, results, data, out):
    cohorts = locked_pairs(data)
    for runs in results.values():
        for x in runs.values():
            if x is None:
                continue
            valid = x["valid"]
            check(valid.shape == (299,) and x["lists"].shape == (299, 10), "只允许原 299 个目标")
            ids = x["lists"][valid]
            check(ids.dtype.kind in "iu" and (ids >= 0).all() and (ids < 5000).all()
                  and not (np.diff(np.sort(ids, axis=1), axis=1) == 0).any()
                  and (data["train_label"][ids] == data["label"][valid, None]).all(),
                  "同类名单 ID 或标签不符")
    rows, paired, checks, local = metrics(group, results, cohorts)
    np.savez_compressed(out / f"metrics_{group}.npz", target_id=data["target_id"], **local)
    return rows, paired, checks
