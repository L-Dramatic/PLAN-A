"""第 006 轮。固定投影编号，按 K 组、Q 组分别组成四份名单。"""
import numpy as np

from diagnose_lds import check
from factorial002 import overlap
from metrics004 import SEEDS, extremes
from swap import mean


CELLS = ("AA", "AB", "BA", "BB")
EDGES = ("AA_AB", "BA_BB", "AA_BA", "AB_BB", "AA_BB", "AB_BA")


def validate(cells):
    check(set(cells) == set(CELLS), "四格不完整")
    valid = np.ones(299, bool)
    coverage = {}
    for name in CELLS:
        check(set(cells[name]) == set(SEEDS), "投影种子不完整")
        coverage[name] = {}
        for s in SEEDS:
            x = cells[name][s]
            ids, ok, tie = x["lists"], x["valid"], x["ties"]
            check(x.get("seed", s) == s and ids.shape == (299, 10)
                  and ok.shape == tie.shape == (299,) and ok.dtype == tie.dtype == bool
                  and ids.dtype.kind in "iu", "投影种子、名单或标记未对齐")
            check((ids[ok] >= 0).all() and (ids[ok] < 5000).all()
                  and (np.diff(np.sort(ids[ok], axis=1), axis=1) > 0).all()
                  and not (tie & ~ok).any(), "训练 ID 或并列标记无效")
            valid &= ok
            coverage[name][str(s)] = dict(valid=int(ok.sum()), tied=int(tie.sum()))
    return valid, coverage


def distances(cells, valid):
    """每项形状为 [4, 有效目标数]。方向是字段名中从左到右、从右到左。"""
    ids = {k: np.stack([cells[k][s]["lists"][valid] for s in SEEDS]) for k in CELLS}
    values = {}
    for name in EDGES:
        x, y = (ids[k] for k in name.split("_"))
        values[name] = np.stack([10 - overlap(a, b) for a, b in zip(x, y)])
        values[name+"_forward"] = ~(x[:, :, :1] == y).any(axis=2)
        values[name+"_reverse"] = ~(y[:, :, :1] == x).any(axis=2)
        values[name+"_drop1"] = (values[name+"_forward"].astype(float) + values[name+"_reverse"]) / 2
    for suffix in ("", "_forward", "_reverse", "_drop1"):
        values["T"+suffix] = values["AA_BB"+suffix]
        for key, a, b in (("DQ", "AA_AB", "BA_BB"), ("DK", "AA_BA", "AB_BB")):
            values[key+suffix] = (values[a+suffix].astype(float) + values[b+suffix]) / 2
    values["delta"] = values["DQ"] - values["DK"]
    return values


def bounds(values):
    """固定目标及种子逐项查界，两条对角线均受同一上下界约束。"""
    audit = {}
    for diag in ("AA_BB", "AB_BA"):
        low = values[diag] - abs(values["delta"])
        high = values["DQ"] + values["DK"] - values[diag]
        check((low >= 0).all() and (high >= 0).all(), "换图距离违反三角不等式")
        audit[diag] = dict(checked=low.size, min_lower_slack=float(low.min()) if low.size else None,
                           min_upper_slack=float(high.min()) if high.size else None,
                           lower_equal=int((low == 0).sum()), upper_equal=int((high == 0).sum()))
    return audit


def decide(delta, loo):
    """仅全体目标用于主判断。四次留一只要求方向一致。"""
    if delta is None or len(loo) != 4 or None in loo:
        return "pending"
    if delta >= .5 and min(loo) > 0:
        return "Q"
    if delta <= -.5 and max(loo) < 0:
        return "K"
    return "unclear"


def summarize(stratum, use, valid, tied, values):
    rows = []
    select = use[valid]
    data = {k: x[:, select] for k, x in values.items()}
    seeds = np.asarray(SEEDS)
    plans = [("all", np.ones(len(SEEDS), bool), None)]
    plans += [("seed", seeds == s, None) for s in SEEDS]
    plans += [("omit", seeds != s, s) for s in SEEDS]
    for scope, include, omitted in plans:
        row = dict(stratum=stratum, scope=scope, seeds=" ".join(map(str, seeds[include])),
                   omitted=omitted, targets=int(use.sum()), n=int(select.sum()),
                   observations=int(select.sum() * include.sum()),
                   tied_targets=int(tied[include][:, valid & use].any(0).sum()))
        row.update({k: mean(x[include].mean(axis=0)) for k, x in data.items()})
        rows.append(row)
    # 逐目标先平均四个投影，另列单个目标、单个投影的极值，均不公开 ID。
    summary = dict(
        main={k: rows[0][k] for k in ("targets", "n", "T", "DQ", "DK", "delta")},
        seed_delta=[r["delta"] for r in rows if r["scope"] == "seed"],
        omit_delta=[r["delta"] for r in rows if r["scope"] == "omit"],
        targets={k: extremes(data[k].mean(axis=0)) for k in ("T", "DQ", "DK", "delta")},
        observations={k: extremes(data[k].ravel()) for k in ("T", "DQ", "DK", "delta")},
        first_drops={k: [int(data[k+suffix].sum()) for suffix in ("_forward", "_reverse")]
                     for k in EDGES})
    return rows, summary


def analyze(cells, per_target):
    """四个格子、四个种子共同有效。涉及组由原名单频数确定，不据互换结果筛选。"""
    valid, coverage = validate(cells)
    count = np.asarray(per_target)
    check(count.shape == (299,) and np.isfinite(count).all() and (count >= 0).all()
          and np.array_equal(count, count.astype(int)), "极端频数未与探索目标对齐")
    tied = np.stack([np.logical_or.reduce([cells[k][s]["ties"] for k in CELLS]) for s in SEEDS])
    values = distances(cells, valid)
    audit = dict(coverage=coverage, bounds=bounds(values), seeds=list(SEEDS), summary={})
    rows = []
    for name, use in (("all", np.ones_like(valid)), ("involved", count > 0)):
        block, summary = summarize(name, use, valid, tied, values)
        rows.extend(block)
        audit["summary"][name] = summary
    main = audit["summary"]["all"]
    audit["decision"] = decide(main["main"]["delta"], main["omit_delta"]) if valid.all() else "pending"
    return rows, audit, dict(valid=valid, tied=tied, per_target=count, **values)


def relation(weights, count_diff, q_diff):
    """按目标与训练图组合数加权。不把重复训练图视为独立观测。"""
    n = int(weights.sum())
    result = dict(n=n, distinct_train=int((weights > 0).sum()))
    if not n:
        return result
    w = weights / n
    x, y = count_diff, q_diff
    u, v = x - w @ x, y - w @ y
    denom = np.sqrt((w @ (u*u)) * (w @ (v*v)))
    varied = np.ptp(x[weights > 0]) > 0 and np.ptp(y[weights > 0]) > 0
    result.update(mean_count_diff=float(w @ x), mean_q_diff=float(w @ y),
                  mean_abs_count_diff=float(w @ abs(x)), mean_abs_q_diff=float(w @ abs(y)),
                  pearson=float(np.clip((w @ (u*v)) / denom, -1., 1.)) if varied and denom else None,
                  opposite=int(weights[x*y < 0].sum()), same=int(weights[x*y > 0].sum()),
                  zero=int(weights[x*y == 0].sum()), by_count_sign={})
    for key, keep in (("A_more", x > 0), ("equal", x == 0), ("B_more", x < 0)):
        size = int(weights[keep].sum())
        result["by_count_sign"][key] = dict(n=size, mean_q_diff=(
            float(weights[keep] @ y[keep] / size) if size else None))
    return result


def association(cells, data, qa, qb, counts):
    """仅作描述。训练图入样次数差和 Q 差均用 A 减 B，入选频数只由 AA 与 BB 决定。"""
    valid, _ = validate(cells)
    check(valid.all(), "需完整四格名单")
    labels, train = data["label"], data["train_label"]
    check(labels.shape == (299,) and train.shape == (5000,)
          and np.array_equal(data["train_id"], np.arange(5000)), "同类候选或训练 ID 错位")
    ca, cb = (np.asarray(counts[k]) for k in ("A", "B"))
    for c in (ca, cb):
        check(c.shape == (5000,) and (c >= 0).all() and (c <= 10).all() and c.sum() == 25000
              and np.array_equal(c, c.astype(int)), "训练半集计数错误")
    for q in (qa, qb):
        check(q.shape == (5000,) and np.isfinite(q).all() and (q >= 0).all() and (q <= 1).all(),
              "Q 维度或数值异常")
    count_diff = ca.astype(float) - cb
    q_diff = qa.astype(float) - qb
    # 每个同类候选只按其出现的目标个数计权。相同训练图另给去重统计。
    weights = dict(candidates=np.zeros(5000, int), selected=np.zeros(5000, int),
                   extreme=np.zeros(5000, int), A_frequent=np.zeros(5000, int),
                   B_frequent=np.zeros(5000, int))
    for t, label in enumerate(labels):
        weights["candidates"] += train == label
        a, b = (np.bincount(np.concatenate([cells[k][s]["lists"][t] for s in SEEDS]),
                            minlength=5000) for k in ("AA", "BB"))
        hit = a+b > 0
        check((train[hit] == label).all(), "原配训练名单跨类")
        weights["selected"] += hit
        weights["extreme"] += abs(a-b) >= 3
        weights["A_frequent"] += a-b >= 3
        weights["B_frequent"] += b-a >= 3
    return {name: dict(combinations=relation(w, count_diff, q_diff),
                       unique=relation((w > 0).astype(int), count_diff, q_diff))
            for name, w in weights.items()}
