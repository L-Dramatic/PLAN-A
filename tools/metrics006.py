"""第 006 轮。先锁定共同分母，逐目标比较，再按冻结的两个重复判断前向 Dropout。"""
from itertools import permutations

import numpy as np

from capture_dattri import check
from factorial002 import overlap
from metrics004 import PAIRS, SEEDS, locked_pairs, pair_repeat, retained_pairs
from metrics005 import EXPECTED, validate_ids
from swap import mean

ORIGINAL = (-1, -1)
DRAWS = tuple((r, d) for r in (0, 1) for d in range(11))
SAME = tuple(zip(SEEDS, SEEDS))
DIFFERENT = tuple(permutations(SEEDS, 2))
GATE = ("T", "cross_different", "lds_A", "lds_B", "gap_A", "gap_B", "gap_cross")
DISTRIBUTIONS = (*GATE, "within_A", "within_B", "first_both", "large")


def common(arms, data):
    """各重复、各次掩码、模型组、投影种子都用同一人群。LDS 和名单独立取交集。"""
    check(set(arms) == {ORIGINAL, *DRAWS}, "缺少原始、D1 或 D10 结果")
    valid = np.ones(len(data["target_id"]), bool)
    ok = valid.copy()
    exceptions = []
    for r, d in (ORIGINAL, *DRAWS):
        runs = arms[r, d]
        check(set(runs) == {"A", "B"}, "权重组不全")
        for g in "AB":
            check(set(runs[g]) == set(SEEDS), "投影种子不全")
            for s in SEEDS:
                x = runs[g][s]
                validate_ids(data, x)
                check(x.get("seed", s) == s and x.get("group", g) == g
                      and x["ok"].shape == x["rho"].shape == x["ties"].shape == valid.shape
                      and x["ok"].dtype == x["ties"].dtype == bool
                      and np.array_equal(np.isfinite(x["rho"]), x["ok"]), "投影、组或 LDS 错位")
                valid &= x["valid"]
                ok &= x["ok"]
                if not x["valid"].all() or x["ok"].sum() != EXPECTED["n_lds"] or x["ties"].any():
                    exceptions.append(dict(r=r, d=d, group=g, seed=s, lists=int(x["valid"].sum()),
                                           lds=int(x["ok"].sum()), ties=int(x["ties"].sum())))
    return valid, ok, exceptions


def group_metrics(a, b, seeds, pairs):
    """a、b 可以来自同一批或不同批权重。配对坐标已映射到共同有效名单。"""
    dist = np.stack([10 - overlap(a[s], b[t]) for s, t in seeds]).mean(0)
    if len(pairs):
        same, swap, gap = np.mean([pair_repeat(a[s], b[t], pairs) for s, t in seeds], axis=0)
    else:
        same, swap, gap = np.empty((3, 0))
    return dist, same, swap, gap


def zero_entries(before, after, old_q, new_q):
    """相对同组、同种子的原始名单。按训练 ID 判定新进，排除原本已入选的零行。"""
    current, prior = [np.stack([x[s] for s in SEEDS]) for x in (after, before)]
    fresh = ~(current[:, :, :, None] == prior[:, :, None, :]).any(axis=3)
    from_zero = old_q[current] == 0
    added = fresh & from_zero
    count = int(added.sum())
    changes = int(fresh.sum())
    return dict(replacements=changes, selected_old_zero=int(from_zero.sum()),
                new_from_zero=count, new_zero_share=count / changes if changes else None,
                new_zero_unique_images=int(np.unique(current[added]).size),
                new_zero_targets=int(added.any(axis=(0, 2)).sum()),
                new_zero_still_zero=int((added & (new_q[current] == 0)).sum())), added.sum(axis=(0, 2))


def values(runs, original, orig_q, q, valid, ok, pairs):
    lists = {g: {s: runs[g][s]["lists"][valid] for s in SEEDS} for g in "AB"}
    a, b = lists["A"], lists["B"]
    v, entries, meta, unit = {}, {}, {}, {}
    # 同一目标内，未出现的同类候选差为零。用带符号计数独立复核大差组合数。
    counts = np.zeros((int(valid.sum()), len(orig_q["A"])), dtype=np.int8)
    for g, x in lists.items():
        z = np.asarray(q[g], np.float64)
        check(z.shape == (counts.shape[1],) and np.isfinite(z).all()
              and (z >= 0).all() and (z <= 1).all(), "Q 无效或行数不符")
        norm = np.linalg.norm(z)
        unit[g] = z / norm if norm else None
        meta["q_zeros_" + g] = int((z == 0).sum())
        v["within_"+g], v["same_"+g], v["swap_"+g], v["gap_"+g] = group_metrics(x, x, PAIRS, pairs)
        v["lds_"+g] = np.mean([runs[g][s]["rho"][ok] for s in SEEDS], axis=0)
        base = {s: original[g][s]["lists"][valid] for s in SEEDS}
        entries[g], v["mean_new_from_zero_"+g] = zero_entries(base, x, orig_q[g], z)
        for field in ("replacements", "new_from_zero"):
            meta[field+"_"+g] = entries[g][field]
        for s in SEEDS:
            counts[np.arange(len(counts))[:, None], x[s]] += (1 if g == "A" else -1)
    meta["q_unit_distance"] = (float(np.linalg.norm(unit["A"] - unit["B"]))
                               if all(x is not None for x in unit.values()) else None)
    v["large"] = (np.abs(counts) >= 3).sum(axis=1)
    meta["large_count"] = int(v["large"].sum())
    meta["large_targets"] = int((v["large"] > 0).sum())
    v["T"], v["same_cross"], v["swap_cross"], v["gap_cross"] = group_metrics(a, b, SAME, pairs)
    v["cross_different"] = np.mean([10 - overlap(a[s], b[t]) for s, t in DIFFERENT], axis=0)
    for name, x, y in (("A_to_B", a, b), ("B_to_A", b, a)):
        lost = np.stack([~(x[s][:, :1] == y[s]).any(1) for s in SEEDS])
        meta["first_lost_" + name] = int(lost.sum())
        v["first_" + name] = lost.mean(0)
    v["first_both"] = .5 * (v["first_A_to_B"] + v["first_B_to_A"])
    return v, entries, meta


def difference(name, x, y):
    delta = x[name] - y[name]
    # 计数指标均为 1/240 的整数倍（6 对、12 对、4 对双向或其十次均值）。
    # 恢复整数分子，以免同一有理数因求均值的次序被判作一正一负。
    if name.startswith("lds_"):
        return delta
    ticks = np.rint(delta * 240)
    check(np.allclose(delta * 240, ticks, rtol=0, atol=1e-9), "换图或交集分母异常")
    return ticks / 240


def describe(delta):
    q = np.quantile(delta, [0, .1, .5, .9, 1]).tolist() if len(delta) else [None] * 5
    return dict(n=len(delta), mean=mean(delta), minimum=q[0], p10=q[1], median=q[2], p90=q[3],
                maximum=q[4], negative=int((delta < 0).sum()), zero=int((delta == 0).sum()),
                positive=int((delta > 0).sum()))


def decision(denominators, effects):
    """只按 D10 减原始的七项条件判断。D10 减 D1 单列描述。"""
    if any(denominators[k] != n for k, n in EXPECTED.items()):
        return dict(status="pending", expected=EXPECTED, repeats={})
    repeats = {}
    for r in (0, 1):
        x, vs_d1 = effects[r]
        flags = dict(T=x["T"] <= -.5, cross_different=x["cross_different"] < 0,
                     lds_A=x["lds_A"] >= -.01, lds_B=x["lds_B"] >= -.01,
                     gap_A=x["gap_A"] >= -.25, gap_B=x["gap_B"] >= -.25,
                     gap_cross=x["gap_cross"] >= -.25)
        better, averaged = x["T"] < 0, vs_d1["T"] < 0
        repeats[str(r)] = dict(delta_vs_original=x, delta_vs_D1=vs_d1, criteria=flags,
                               failed=[k for k, passed in flags.items() if not passed],
                               T_better_than_original=better, T_better_than_D1=averaged)
    return dict(status="stop" if any(r["failed"] for r in repeats.values()) else "candidate",
                repeats=repeats)


def metrics(arms, data, orig_q, new_q, pair_columns):
    check(set(new_q) == set(DRAWS) and set(orig_q) == {"A", "B"}
          and all(set(q) == {"A", "B"} for q in new_q.values()), "Q 缺少重复、掩码或权重组")
    valid, ok, exceptions = common(arms, data)
    pairs = retained_pairs(pair_columns, valid)
    n = dict(n_lists=int(valid.sum()), n_lds=int(ok.sum()), n_pairs=len(pairs))
    rows, audits, effects = [], {}, {}
    local = dict(target_id=data["target_id"], valid=valid, ok=ok, pairs=pairs)

    def save(name, method, r, d, cur, meta, entries=None, d1=None):
        audit = audits[name] = {}
        if entries is not None:
            audit["zero_entries"] = entries
        row = dict(method=method, r=r, d=d, **n, **meta, **{k: mean(v) for k, v in cur.items()})
        local.update({name+"_"+k: a for k, a in cur.items()})
        for key, ref in (("original", base), ("D1", d1)):
            if ref is None:
                continue
            stats = {}
            for k in DISTRIBUTIONS:
                delta = difference(k, cur, ref)
                stats[k] = describe(delta)
                if not k.startswith("lds_") and len(delta):
                    stats[k]["mean"] = float(np.rint(delta * 240).sum() / (240 * len(delta)))
                local[f"{name}_minus_{key}_{k}"] = delta
                if key == "original":
                    row["delta_"+k] = stats[k]["mean"]
            if method != "Original":
                audit["delta_vs_"+key] = stats
        rows.append(row)

    def compute(key, q):
        return values(arms[key], arms[ORIGINAL], orig_q, q, valid, ok, pairs)

    base, zero, extra = compute(ORIGINAL, orig_q)
    save("Original", "Original", -1, -1, base, extra, zero)
    for r in (0, 1):
        vectors, scalars = [], []
        for d in range(10):
            v, entries, meta = compute((r, d), new_q[r, d])
            save(f"r{r}_d{d}", "D1", r, d, v, meta, entries)
            vectors.append(v)
            scalars.append(meta)
        # D1 只平均十份指标，每个 d 已独立取名单、计数和计算 LDS。
        d1 = {k: np.mean([v[k] for v in vectors], axis=0) for k in vectors[0]}
        meta = {k: (None if any(v[k] is None for v in scalars)
                    else mean([v[k] for v in scalars])) for k in scalars[0]}
        save(f"r{r}_D1_mean", "D1_mean", r, -1, d1, meta)
        v, entries, meta = compute((r, 10), new_q[r, 10])
        name = f"r{r}_d10"
        save(name, "D10", r, 10, v, meta, entries, d1)
        effects[r] = [{k: audits[name]["delta_vs_"+key][k]["mean"] for k in GATE}
                      for key in ("original", "D1")]
    audit = dict(common=n, exceptions=exceptions, arms=audits, decision=decision(n, effects))
    return rows, audit, local


def analyze(arms, data, orig_q, new_q):
    pairs = locked_pairs(data)[111]
    check(all(q[g].shape == (5000,) for q in [orig_q, *new_q.values()] for g in "AB"),
          "Q 需与原 5000 个训练 ID 对齐")
    rows, audit, local = metrics(arms, data, orig_q, new_q, pairs)
    audit["constant_truth"] = int((np.ptp(data["truth"], axis=0) == 0).sum())
    return rows, audit, local
