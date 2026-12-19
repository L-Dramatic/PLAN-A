"""第 007 轮。先分别锁定名单、LDS 和配对分母，再比较三种权重。"""
import numpy as np

from capture006 import score
from capture_dattri import check
from factorial002 import overlap
from freeze007 import GATE
from history006 import counts, frequency
from metrics004 import SEEDS, locked_pairs, retained_pairs
from metrics006 import group_metrics
from replay003 import evaluate
from replay006 import crossed
from swap006 import distances, validate
from weights007 import describe

METHODS = ("Original", "Balanced", "Out")
PLANS = [("all", SEEDS), *(("seed", (s,)) for s in SEEDS),
         *(("omit", tuple(t for t in SEEDS if t != s)) for s in SEEDS)]


def evaluate_arm(kernels, weights, data):
    cells = crossed(kernels, weights, data)
    valid, coverage = validate(cells)
    group = {g: cells[g+g] for g in "AB"}
    ok = np.ones(299, bool)
    for g in "AB":
        for s in SEEDS:
            run = group[g][s]
            ev = evaluate(score(kernels[g][s], weights[g]), data)
            check(all(np.array_equal(ev[k], run[k]) for k in ("valid", "lists", "ties")), "回放名单错位")
            run.update(ok=ev["ok"], rho=ev["rho"])
            ok &= ev["ok"]
            coverage[g+g][str(s)]["lds"] = int(ev["ok"].sum())
    return dict(cells=cells, group=group, valid=valid, ok=ok, coverage=coverage)


def masks(arms, pairs):
    valid, ok = (np.logical_and.reduce([a[k] for a in arms]) for k in ("valid", "ok"))
    kept = retained_pairs(pairs, valid)
    sizes = [int(valid.sum()), int(ok.sum()), len(kept)]
    return (valid, ok, kept), sizes


def vectors(arm, mask, seeds):
    valid, ok, pairs = mask
    pick = [SEEDS.index(s) for s in seeds]
    d = distances(arm["cells"], valid)
    out = {key: d[key][pick].mean(0) for key in
           ("T", "DQ", "DK", "T_forward", "T_reverse", "T_drop1", "DQ_drop1", "DK_drop1")}
    ids = {g: {s: arm["group"][g][s]["lists"][valid] for s in seeds} for g in "AB"}
    for g in "AB":
        out["lds_"+g] = np.stack([arm["group"][g][s]["rho"][ok] for s in seeds]).mean(0)
    for key, a, b in (("A", "A", "A"), ("B", "B", "B"), ("cross", "A", "B")):
        combos = [(s, s) for s in seeds] if a != b else [(s, t) for s in seeds for t in seeds if s < t]
        if combos:
            dist, same, swap, gap = group_metrics(ids[a], ids[b], combos, pairs)
            if a == b:
                out["within_"+key] = dist
            out["same_"+key], out["swap_"+key], out["gap_"+key] = same, swap, gap
    if len(seeds) > 1:
        out["cross_different"] = np.mean([10-overlap(ids["A"][s], ids["B"][t])
                                         for s in seeds for t in seeds if s != t], axis=0)
    return out


def differences(x, ref):
    out = {}
    for k in x:
        delta = x[k]-ref[k]
        if not k.startswith("lds_"):
            # 6、12、4 或留一后的 3、6 个组合，双向与两边平均至多再除四。
            ticks = np.rint(delta*48)
            check(np.allclose(ticks, delta*48, atol=1e-10, rtol=0), "非预期分母")
            delta = ticks/48
        out[k] = dict(describe(delta), lower=int((delta < 0).sum()), equal=int((delta == 0).sum()),
                      higher=int((delta > 0).sum()))
    return out


def direct(bal, other, h, mask, local):
    """同组同种子 Out 相对 Balanced。单独查看缺一侧时退回原值的行。"""
    valid, ok, _ = mask
    audit = {}
    for g in "AB":
        a, b = (arm["group"][g] for arm in (bal, other))
        x, y = [np.stack([z[s]["lists"][valid] for s in SEEDS]) for z in (a, b)]
        changes = np.stack([10-overlap(i, j) for i, j in zip(x, y)])
        per = np.stack([b[s]["rho"][ok]-a[s]["rho"][ok] for s in SEEDS])
        local[g+"_direct_change"], local[g+"_direct_lds"] = changes, per
        entries = {}
        for n in (0, 10):
            affected = h[g].sum(0) == n
            hit, hit2 = affected[x], affected[y]
            any_hit = hit.any(2) | hit2.any(2)
            entries[str(n)] = dict(images=int(affected.sum()), balanced_hits=int(hit.sum()),
                                   out_hits=int(hit2.sum()), lists=int(any_hit.sum()),
                                   changed_lists=int((any_hit & (changes > 0)).sum()),
                                   without_hits=describe(changes[~any_hit]))
        audit[g] = dict(lists=changes.size, same_rate=float((changes == 0).mean()),
                        same=int((changes == 0).sum()), replaced=describe(changes),
                        balanced_first_lost=int((~(x[:, :, :1] == y).any(2)).sum()),
                        out_first_lost=int((~(y[:, :, :1] == x).any(2)).sum()),
                        lds_delta=describe(per), target_lds_delta=describe(per.mean(0)), fallback=entries)
    return audit


def decision(rows, wins):
    def block(ref, candidate):
        return [r for r in rows if r["comparison"] == ref and r["method"] == candidate]

    def test(category, name, primary):
        subset = block(category, name)
        row = subset[0]
        if [row[k] for k in ("n_lists", "n_lds", "n_pairs")] != GATE["required"]:
            return dict(status="pending")
        passed = {"lds_"+g: row["delta_lds_"+g] >= -GATE["lds_loss"] for g in "AB"}
        passed.update({"gap_"+g: row["delta_gap_"+g] >= -GATE["gap_loss"] for g in ("A", "B", "cross")})
        if primary:
            for k in ("T", "DQ"):
                passed[k] = row["delta_"+k] <= -GATE["min_gain"]
                omitted = [r["delta_"+k] for r in subset if r["scope"] == "omit"]
                passed["omit_"+k] = len(omitted) == 4 and max(omitted) < 0
                passed["wins_"+k] = wins[k] >= GATE["strict_wins"]
            passed["different"] = row["delta_cross_different"] < 0
        else:
            passed["T"] = row["delta_T"] <= GATE["out_extra"]
        status = ("candidate" if primary else "out_sufficient") if all(passed.values()) else (
            "stop" if primary else "out_insufficient")
        return dict(status=status, passed=passed, failed=[k for k, v in passed.items() if not v])
    return dict(primary=test("primary", "Balanced", True), alternative=test("out_vs_balanced", "Out", False))


def evaluate_all(arms, data, h):
    pairs = locked_pairs(data)[111]
    rows, audit, local = [], {}, dict(target_id=data["target_id"])
    for name, group in (("primary", METHODS[:2]), ("three", METHODS), ("out_vs_balanced", METHODS[1:])):
        mask, sizes = masks([arms[m] for m in group], pairs)
        valid, ok, kept = mask
        local.update({name+"_valid": valid, name+"_ok": ok, name+"_pairs": kept})
        section = audit[name] = dict(sizes=sizes, methods={})
        if name == "out_vs_balanced":
            section["direct"] = direct(arms["Balanced"], arms["Out"], h, mask, local)
        references = {}
        for m in group:
            arm = arms[m]
            record = section["methods"][m] = {}
            for scope, seeds in PLANS:
                x = vectors(arm, mask, seeds)
                ref = references.setdefault(seeds, x)
                diff = differences(x, ref)
                row = dict(comparison=name, method=m, reference=group[0], scope=scope,
                           seeds=" ".join(map(str, seeds)), omitted=next(iter(set(SEEDS)-set(seeds)))
                           if scope == "omit" else None, n_lists=sizes[0], n_lds=sizes[1], n_pairs=sizes[2])
                for k, v in x.items():
                    row[k] = float(v.mean()) if v.size else None
                    row["delta_"+k] = diff[k]["mean"]
                if scope == "all":
                    record["delta"] = diff
                    local.update({name+"_"+m+"_"+k: v for k, v in x.items()})
                elif m != group[0] and name != "primary":
                    record.setdefault(scope, []).append(dict(seeds=list(seeds), delta=diff))
                rows.append(row)
    prior = None
    for m in METHODS:
        group = arms[m]["group"]
        f, stat, _ = frequency(group, data)
        a, b = counts(group, data).values()
        flagged = np.abs(a-b) >= 3
        if prior is None:
            prior = flagged
        local[m+"_flagged"] = flagged
        support = {}
        for g in "AB":
            ids = np.stack([group[g][s]["lists"][group[g][s]["valid"]] for s in SEEDS])
            support[g] = {str(n): int((h[g].sum(0)[ids] == n).sum()) for n in (0, 10)}
        audit[m] = dict(freq=stat, table=f, fallback_hits=support, coverage=arms[m]["coverage"],
                        retained=int((flagged & prior).sum()), new=int((flagged & ~prior).sum()),
                        lost=int((~flagged & prior).sum()), four_zero=int((abs(a-b) == 4).sum()))
        for row in rows:
            if row["scope"] == "all" and row["method"] == m:
                row.update(ge3=stat["ge3"], four_zero=audit[m]["four_zero"], new_ge3=audit[m]["new"],
                           retained_ge3=audit[m]["retained"])
    return rows, audit, local
