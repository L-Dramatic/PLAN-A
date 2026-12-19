"""第 005 轮。固定判据及分母，再比较同一权重组的重复投影和同种子名单。"""
import numpy as np

from diagnose_lds import check
from factorial002 import overlap
from metrics004 import PAIRS, SEEDS, extremes, locked_pairs, projections, retained_pairs, scopes
from swap import mean


MAIN = ("Joint", "DF512", "Fixed-A", "SI")
METHODS = (*MAIN, "SI-fine")
CONTROLS = ("Fixed-A", "DF512")
GRIDS = ("SI", "SI-fine")
CONTRASTS = (("Fixed-A", "DF512"), *((m, ref) for m in GRIDS for ref in CONTROLS))
EXPECTED = dict(n_lists=299, n_lds=298, n_pairs=111)


def deltas(row):
    return {k: row["delta_" + k] for k in ("replaced", "lds", "gap")}


def fixed_rule(main, omitted):
    """以两法共同分母判定。正的 excess 表示超出相应预算，三项不可抵消。"""
    if main is None or any(main[k] != n for k, n in EXPECTED.items()):
        return dict(status="pending", expected=EXPECTED)

    def excess(row):
        d = deltas(row)
        return dict(replaced=d["replaced"]-.25, lds=-d["lds"]-.01, gap=-d["gap"]-.25)

    cost = excess(main)
    failed = [k for k, n in cost.items() if n > 0]
    rescued = [r["omitted"] for r in omitted if failed and max(excess(r).values()) <= 0]
    by_metric = {k: [r["omitted"] for r in omitted if excess(r)[k] <= 0] for k in failed}
    return dict(status="exceeds_budget" if failed else "stop_df", delta=deltas(main),
                excess=cost, failed=failed, rescued_by_omitting=rescued, rescued_by_metric=by_metric,
                unstable=len(rescued) == 1 or any(len(v) == 1 for v in by_metric.values()))


def si_rule(main):
    """两指标反向取舍按任务书预先规定的绝对幅度判断。区分度不作第二张稳定性选票。"""
    if main is None or None in deltas(main).values():
        return dict(direction=None, dominates=None)
    x = deltas(main)
    d, lds = x["replaced"], x["lds"]
    direction = ("prediction_up" if d >= .5 and lds >= .01 else
                 "stability_up" if d <= -.5 and lds <= -.01 else "none")
    return dict(direction=direction, delta=x,
                dominates=d < 0 and lds > 0 and x["gap"] >= 0)


def decide_both(groups):
    """仅 B 判定 Fixed-A 迁移。SI 必须对同一参照、两组权重及两套网格方向一致。"""
    decisions = {g: groups.get(g, {}).get("decision", {}) for g in ("A", "B")}
    primary = decisions["B"].get("fixed", {"status": "pending"})
    conflicts, missing, sensitive, dominates = [], [], [], []
    for ref in CONTROLS:
        tests = [decisions[g].get("si", {}).get(m, {}).get(ref, {})
                 for g in ("A", "B") for m in GRIDS]
        signs = [r.get("direction") for r in tests]
        if None in signs:
            missing.append(ref)
            continue
        if len(set(signs)) == 1 and signs[0] != "none":
            conflicts.append(ref)
        if signs[0] != signs[1] or signs[2] != signs[3]:
            sensitive.append(ref)
        if all(r["dominates"] for r in tests):
            dominates.append(ref)
    status = primary["status"]
    action = ("review_conflict" if conflicts else
              "pending" if missing or status == "pending" else
              "end_selection" if status == "stop_df" else
              "unstable" if primary["unstable"] else "budget_exceeded")
    return dict(fixed_status=status, fixed_B=primary, conflicts=conflicts, grid_sensitive=sensitive,
                si_missing=missing, si_dominates=dominates, action=action)


def validate_ids(data, result):
    ids, label = data["target_id"], data["label"]
    check(np.array_equal(result.get("target_id", ids), ids) and label.shape == ids.shape,
          "目标 ID 或标签错位")
    valid = result["valid"]
    check(valid.shape == ids.shape and valid.dtype == bool
          and result["lists"].shape == (len(ids), 10), "名单维度")
    train = result["lists"][valid]
    check(train.dtype.kind in "iu" and (train >= 0).all() and (train < len(data["train_label"])).all()
          and not (np.diff(np.sort(train, axis=1), axis=1) == 0).any()
          and (data["train_label"][train] == label[valid, None]).all(), "同类训练 ID 不符")


def validate_results(group, results):
    check(group in ("A", "B") and set(results) <= set(METHODS), "权重组或方法名错误")
    coverage, missing = {}, {}
    for method in METHODS:
        runs = results.get(method, {})
        check(set(runs) <= set(SEEDS), "未知投影种子")
        absent = [s for s in SEEDS if runs.get(s) is None]
        if absent:
            missing[method] = absent
        coverage[method] = {}
        for s in SEEDS:
            x = runs.get(s)
            if x is None:
                continue
            check(x.get("group", group) == group and x.get("method", method) == method
                  and x.get("seed", s) == s, "组别、方案或种子错位")
            valid, ok = x["valid"], x["ok"]
            check(x["lists"].shape == (len(valid), 10)
                  and valid.shape == ok.shape == x["rho"].shape == x["ties"].shape
                  and valid.dtype == ok.dtype == x["ties"].dtype == bool
                  and np.array_equal(np.isfinite(x["rho"]), ok), "名单或 LDS 有效性不符")
            coverage[method][str(s)] = dict(lists=int(valid.sum()), lds=int(ok.sum()),
                                            tied=int(x["ties"].sum()))
    return coverage, missing


def quantile(x, q):
    return float(np.quantile(x, q)) if x.size else None


def direct_compare(group, method, ref, results, valid, ok):
    """每种子直接比较两法。合并分布与先对每目标平均的分布分开。"""
    a, b = [np.stack([results[m][s]["lists"][valid] for s in SEEDS]) for m in (method, ref)]
    d = np.stack([10 - overlap(x, y) for x, y in zip(a, b)])
    forward = ~(a[:, :, :1] == b).any(axis=2)
    reverse = ~(b[:, :, :1] == a).any(axis=2)
    delta = np.stack([results[method][s]["rho"][ok] - results[ref][s]["rho"][ok] for s in SEEDS])
    rows = []
    arrays = (d, forward, reverse, delta)
    for scope, seed, x, f, r, y in (
        *(("seed", s, *(v[i] for v in arrays)) for i, s in enumerate(SEEDS)),
        ("all", None, *(v.flatten() for v in arrays)),
        ("target", None, *(v.mean(axis=0) for v in arrays)),
    ):
        rows.append(dict(
            group=group, method=method, reference=ref, scope=scope, seed=seed,
            n_lists=int(valid.sum()), n_lds=int(ok.sum()), list_observations=x.size,
            same=int((x == 0).sum()), same_rate=mean(x == 0), replaced=mean(x),
            median=quantile(x, .5), p90=quantile(x, .9), worst=quantile(x, 1.),
            method_drop1_rate=mean(f), reference_drop1_rate=mean(r), drop1_rate=mean((f+r*1.) / 2),
            lds_observations=y.size, delta_lds=mean(y), lds_min=quantile(y, 0.),
            lds_p10=quantile(y, .1), lds_median=quantile(y, .5), lds_p90=quantile(y, .9),
            lds_max=quantile(y, 1.), lds_abs_mean=mean(abs(y)), lds_abs_p90=quantile(abs(y), .9),
            lds_abs_max=quantile(abs(y), 1.), lds_positive=int((y > 0).sum()),
            lds_zero=int((y == 0).sum()), lds_negative=int((y < 0).sum())))
    return rows, dict(direct=d, method_drop1=forward, reference_drop1=reverse, delta_lds=delta)


def averages(values, seeds):
    s = [SEEDS.index(seed) for seed in seeds]
    p = [i for i, (a, b) in enumerate(PAIRS) if a in seeds and b in seeds]
    out = dict(lds=values["lds"][s].mean(axis=0))
    if p:
        out["replaced"] = values["distance"][p].mean(axis=0)
        out["same"], out["swap"], out["gap"] = values["pairs_111"][p].mean(axis=0)
    else:
        # 只有单份名单时，跨种子交集和换图数未定义。
        out.update({k: np.empty(0) for k in ("replaced", "same", "swap", "gap")})
    return out


def compare(group, subset, results, pairs):
    name = "four" if subset == MAIN else "_vs_".join(subset)
    ref = "DF512" if subset == MAIN else subset[1]
    # 同一张表内，一律先锁定所有参评种子的共同分母，留一也不改目标。
    runs = [results[m][s] for m in subset for s in SEEDS]
    valid = np.logical_and.reduce([x["valid"] for x in runs])
    ok = np.logical_and.reduce([x["ok"] for x in runs])
    positions = retained_pairs(pairs, valid)
    v = {m: projections(results[m], valid, ok, {111: positions}) for m in subset}
    local = dict(valid=valid, ok=ok, positions=positions)
    rows, direct, examples = [], [], {}
    for method in subset:
        cur = v[method]
        local.update({method+"_"+k: val for k, val in cur.items()})
        for scope, seeds, omit in (*scopes(), *(("seed", (s,), None) for s in SEEDS)):
            x, base = averages(cur, seeds), averages(v[ref], seeds)
            diff = {k: x[k] - base[k] for k in x}
            rows.append(dict(
                group=group, comparison=name, method=method, reference=ref,
                scope=scope, seeds=" ".join(map(str, seeds)), omitted=omit,
                n_lists=int(valid.sum()), n_lds=int(ok.sum()), n_pairs=len(positions),
                tied_targets=int(cur["ties"][[SEEDS.index(s) for s in seeds]].any(0).sum()),
                **{k: mean(val) for k, val in x.items()},
                **{"delta_"+k: mean(val) for k, val in diff.items()}))
            if scope == "all" and method != ref:
                examples[method] = {k: extremes(diff[k]) for k in ("replaced", "lds", "gap")}
    if subset != MAIN:
        direct, extra = direct_compare(group, subset[0], ref, results, valid, ok)
        local.update(extra)
    return rows, direct, examples, local


def metrics(group, results, pairs):
    coverage, missing = validate_results(group, results)
    rows, direct, local = [], [], {}
    main, examples, omitted = {}, {}, []
    # SI-fine 只作固定细网格的敏感性分析，不影响四法及主比较的分母。
    for subset in (MAIN, *CONTRASTS):
        if any(m in missing for m in subset):
            continue
        r, d, e, arrays = compare(group, subset, results, pairs)
        name = r[0]["comparison"]
        rows.extend(r)
        direct.extend(d)
        examples[name] = e
        local.update({name+"_"+k: a for k, a in arrays.items()})
        if subset != MAIN:
            main[subset] = next(x for x in r if x["scope"] == "all" and x["method"] == subset[0])
            if subset == CONTRASTS[0]:
                omitted = [x for x in r if x["scope"] == "omit" and x["method"] == subset[0]]
    fixed = fixed_rule(main.get(CONTRASTS[0]), omitted)
    si = {m: {ref: si_rule(main.get((m, ref))) for ref in CONTROLS} for m in GRIDS}
    audit = dict(coverage=coverage, missing=missing, decision=dict(fixed=fixed, si=si),
                 extremes=examples, seed_pairs=[list(p) for p in PAIRS])
    return rows, direct, audit, local


def analyze(group, results, data, out):
    pairs = locked_pairs(data)[111]
    truth_constant = np.ptp(data["truth"], axis=0) == 0
    for runs in results.values():
        for x in runs.values():
            if x is not None:
                validate_ids(data, x)
    rows, direct, checks, local = metrics(group, results, pairs)
    checks["constant_truth"] = int(truth_constant.sum())
    for method, runs in results.items():
        for s, x in runs.items():
            if x is None:
                continue
            stats = checks["coverage"][method][str(s)]
            stats.update(invalid_lds_constant_truth=int((~x["ok"] & truth_constant).sum()),
                         invalid_lds_other=int((~x["ok"] & ~truth_constant).sum()))
    np.savez_compressed(out / f"metrics_{group}.npz", target_id=data["target_id"], **local)
    return rows, direct, checks
