"""从两轮本机冻结缓存复算。无参数时只用公开文件核对可重建部分。"""
import argparse
from pathlib import Path
import numpy as np

from export_pair_supplement import MAIN, baseline, read_csv, read_json, verify
from metrics013 import (EPS, check, close, concentration, pair_tensor, score, selectors,
                        split_stats, splits, subsets)

TAGS = ("011", "012")
SUP = Path("reports/012/supplement")
PUBLIC = Path("reports/013")
EXPECTED = {"011":(.006839804709, [258, 208, 236, 175, 248, 193], [308, 183], 667),
            "012":(.001987847416, [319, 313, 243, 272, 279, 292], [350, 219], 41)}


def public_baseline(tag, source, raw=None):
    meta, _, repeats = source
    verify(tag, SUP/tag, source, raw)
    sub, error = subsets(pair_tensor(read_csv(SUP/tag/"repeat_pairs.csv")), raw)
    reg, matrix, _, count = EXPECTED[tag]
    check(sub[4]["V_positive"] == 924 and sub[4]["P_positive"] == count, "六元回归")
    if tag == "012":
        check(sub[6]["P_negative"] == 495, "八元回归")
    def series(field):
        lookup = {(r["layout"], int(r["r"])):float(r[field]) for r in repeats}
        return np.array([[lookup[side, r] for r in range(12)] for side in "CF"])
    # 仅作代码回归，先跨目标平均再取符号。
    regression = score(series("G")[..., None], 6)[0]["B"]
    close(regression, reg, 1e-10)
    halves = selectors(12, 6).astype(float) @ series("delta").T/6
    public_split = split_stats(np.stack([halves[:462].T, halves[::-1][:462].T], axis=2))
    check([public_split[k] for k in ("N_CC", "N_CF", "N_FC", "N_FF", "C_common", "F_common")]
          == matrix, "公开分半回归")
    return sub, public_split, dict(aggregate_G_regression_only=regression, subset_max_error=error)


def restore(tag, source, y, a, b):
    from diagnostics012 import split
    from summarize011 import analyze
    # 沿用原实现逐项复原主量、反序、去一和分半。
    old = read_json(Path("reports/012/checks.json"))["panels"][tag]
    summary, repeats, audit = analyze(MAIN, y, a, b)
    check(audit == old[MAIN], "历史分析不一致")
    for rows, ref in zip((summary, repeats), source[1:]):
        check(len(rows) == len(ref) and all(
            all(str(v) == r[k] for k,v in row.items()) for row,r in zip(rows, ref)), "历史表不一致")
    z = y-y.mean(2, keepdims=True)
    v = a-b
    g = (z*v).sum(2)
    direct = (y*v).sum(2)
    close(g, direct)
    norm = np.linalg.norm(z, axis=2)
    keep = (norm > EPS).all((0, 1))
    check(int(keep.sum()) == audit["pearson"]["n"], "历史分母")
    u = z[..., keep]/norm[..., keep][:, :, None, :]
    d = g[..., keep]/norm[..., keep]
    close(d, (a[:, keep]*u).sum(2)-(b[:, keep]*u).sum(2))
    split_ref = split(y[..., keep], v[:, keep], d)
    for name in ("y_first", "d_first"):
        for side in "CF":
            ref = old["diagnostics"]["halves"][name][side]
            for k, val in ref.items():
                close(val, split_ref[name][side][k])
    return g, keep, u, d, split_ref, float(abs(g-direct).max())


def evaluate(tag, source, y, a, b, test_labels, train_labels):
    from digits013 import components, digit_rows
    from verify013 import cross_score, cross_splits, cross_swaps
    g, keep, u, d, ref, proj_error = restore(tag, source, y, a, b)
    subset_rows, public_split, audit = public_baseline(tag, source, (g, d))
    audit.update(records=480, historical_tables=True, projection_max_error=proj_error)
    summary, omissions, errors = [], [], []
    for m in (6, 1, 3):
        row, bt, mismatch, halves = score(g, m, (y, a, b))
        errors.append(cross_score((y*(a-b)).sum(2), row, bt))
        summary.append(dict(role="primary" if m == 6 else "sensitivity", **row,
                            **concentration(bt)))
        if m == 6:
            primary, different = bt, mismatch
            full_d = np.full_like(g, np.nan)
            full_d[..., keep] = d
            halves_rows = splits(halves, full_d)
            cross_splits(y, a, b, full_d, halves_rows)
            check([halves_rows[0][s+"_opposite"] for s in "CF"] == EXPECTED[tag][2], "Y 分半")
            for k, v in public_split.items():
                close(halves_rows[1][k], v)
            for h, name in zip(halves_rows, ("y_first", "d_first")):
                check(h["targets"] == ref["common"], "分半分母")
                for side in "CF":
                    for k,v in ref[name][side].items():
                        if k != "n":
                            close(h[side+"_"+k], v)
    for r in range(12):
        idx = np.arange(12) != r
        row, bt, _, _ = score(g[:, idx], 6, (y[:, idx], a, b))
        errors.append(cross_score((y[:, idx]*(a-b)).sum(2), row, bt))
        omissions.append(dict(omit=r, **row))
    audit.update(score_max_error=max(errors), omit_min=min(r["B"] for r in omissions),
                 omit_max=max(r["B"] for r in omissions),
                 sign_disagreements=sum(r["sign_disagreements"] for r in summary+omissions))
    parts = components(u, (a-b)[:, keep], train_labels)
    audit["swaps_max_error"] = cross_swaps(u, (a-b)[:, keep], train_labels, parts)
    reference, = [r for r in read_csv(Path("reports/012/diagnostics.csv"))
                  if r["panel"] == tag and r["scope"] == "u_common"]
    digits, err = digit_rows(primary, different, test_labels, keep, d, parts,
                             read_csv(SUP/tag/"by_digit.csv"), reference)
    audit["weighted_max_error"] = err
    return dict(summary=summary, leave_one=omissions, split_summary=halves_rows,
                digit_diagnostics=digits, subsets=subset_rows), audit


def gate(primary, omissions):
    check(len(omissions) == 12 and {r["omit"] for r in omissions} == set(range(12))
          and primary["m"] == 6 and all(r["m"] == 6 for r in omissions), "预算判断输入")
    conditions = dict(primary=primary["B"] > 0, leave=all(r["B"] > 0 for r in omissions),
                      score_C=primary["B_score_C"] > 0, score_F=primary["B_score_F"] > 0)
    return dict(**conditions, passed=all(conditions.values()))


def build(path):
    from capture_dattri import digest
    from digits013 import portions
    from freeze007 import write
    from freeze013 import load, LOCK
    from swap import write_rows
    data, audit = {}, {}
    for tag, source, *inputs in load():
        rows, info = evaluate(tag, source, *inputs)
        info["gate"] = gate(rows["summary"][0], rows["leave_one"])
        data[tag], audit[tag] = rows, info
    shares = portions({tag:d["digit_diagnostics"] for tag,d in data.items()})
    close([shares["net012"], shares["change"]], [.8591, .5642], 5e-5)
    path.mkdir(parents=True, exist_ok=False)
    for key in data["011"]:
        write_rows(path/(key+".csv"), [dict(panel=t, **row) for t in TAGS for row in data[t][key]])
    result = dict(frozen=read_json(LOCK), lock_sha256=digest(LOCK), panels=audit, digit01_share=shares,
                  recommend_new_confirmation=all(audit[t]["gate"]["passed"] for t in TAGS),
                  csv_sha256={p.name:digest(p) for p in path.glob("*.csv")})
    write(path/"checks.json", result)
    print(digest(path/"checks.json"), result["recommend_new_confirmation"])


def public(path):
    from export_pair_supplement import sha
    info = read_json(path/"checks.json")
    for name, expected in info["csv_sha256"].items():
        check(sha((path/name).read_bytes()) == expected, name)
    flags = []
    for tag in TAGS:
        def rows(name):
            return [r for r in read_csv(path/(name+".csv")) if r["panel"] == tag]
        sub, split, _ = public_baseline(tag, baseline(tag))
        for table, rebuilt in ((rows("subsets"), sub), (rows("split_summary")[1:], [split])):
            for line, result in zip(table, rebuilt, strict=True):
                for k,v in result.items():
                    close(float(line[k]), v)
        c, = [x for x in rows("summary") if x["role"] == "primary"]
        omit = rows("leave_one")
        def numeric(row):
            return {k:float(row[k]) for k in ("m", "B", "B_score_C", "B_score_F", "omit") if k in row}
        flag = gate(numeric(c), list(map(numeric, omit)))
        check(flag == info["panels"][tag]["gate"], "公开判定")
        flags.append(flag["passed"])
        digits = rows("digit_diagnostics")
        for k, n in [("B6", "n_G"), ("different_rate", "n_G"), ("delta_obs", "n_d")]:
            value = sum(float(x[k])*int(x[n]) for x in digits[:10])/int(digits[-1][n])
            close(value, float(digits[-1][k]))
        close(float(digits[-1]["B6"]), float(c["B"]))
        print(tag, "public checks PASS", flag)
    check(all(flags) == info["recommend_new_confirmation"], "合取判断")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out:
        build(args.out)
    public(args.out or PUBLIC)
