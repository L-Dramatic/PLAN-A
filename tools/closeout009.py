"""第八轮收尾。只按原配对做事后尺度分解，不选方法。"""
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import rankdata

import freeze008
import panel008
from capture_dattri import check, digest
from freeze007 import write
from metrics004 import locked_pairs
from metrics008 import support
from summarize_001 import read, table
from swap import write_rows

ROOT = Path("reports/008")
PIN = "a4febf277b82bdeccf142894d3e03c5571de4ddeb85635e85f5e138e2c4bb936"


def verify():
    check(digest(ROOT/"checks.json") == PIN, "008 核验摘要")
    c = read(ROOT/"checks.json")
    for folder, key in ((ROOT, "csv_sha256"), (Path("tools"), "script_sha256")):
        for f, h in c[key].items():
            check(digest(folder/f) == h, f)
    row, = [r for r in table(ROOT/"jackknife.csv") if r["panel"] == "old"
            and r["statistic"] == "S_D10"]
    a = c["results"]["old"]["jackknife"]["S_D10"]
    check(row == {k: str(v) for k, v in a.items()}, "008 删一原表")
    line = (f"| 旧 | D10 S | {a['minimum']:.6f} | {a['maximum']:.6f} | "
            f"{a['flips']} | {a['se']:.6f} |")
    check(line in (ROOT/"REPORT.md").read_text(encoding="utf8"), "008 更正")
    return c


def decompose(x, t, s, group):
    sx, st = (v.std(0, ddof=1) for v in (x, t))
    b = 2*sx*st
    good = b > 0
    corr = np.full(len(s), np.nan)
    for k in np.flatnonzero(good):
        corr[k] = np.corrcoef(x[:, k], t[:, k])[0, 1]
    check((s[~good] == 0).all() and np.allclose(b[good]*corr[good], s[good],
          atol=1e-12, rtol=1e-13), "S 与相关系数")
    rows = []
    for label, mask in (("379", group), ("other", ~group)):
        r = corr[mask & good]
        total = b[mask].sum()
        rows.append(dict(digits=label, n=int(mask.sum()), mean_S=float(s[mask].mean()),
                         mean_sd_X=float(sx[mask].mean()), mean_sd_T=float(st[mask].mean()),
                         B=float(b[mask].mean()), R=float(s[mask].sum()/total) if total else None,
                         median_r=float(np.median(r)) if len(r) else None, n_r=len(r)))
    a, o = rows
    scale = association = None
    gap = a["mean_S"]-o["mean_S"]
    if a["R"] is not None and o["R"] is not None:
        scale = (a["B"]-o["B"])*(a["R"]+o["R"])/2
        association = (a["R"]-o["R"])*(a["B"]+o["B"])/2
        check(abs(gap-scale-association) < 1e-12, "两组分解")
    return rows, dict(gap=gap, scale=scale, association=association)


def closeout():
    c = verify()
    x, lock = freeze008.load()
    ix, y, record = panel008.verified(x)
    check(c["frozen"] == lock and c["panel"] == record, "008 数据绑定")
    p = x["pairs"]
    check(np.array_equal(p, locked_pairs(dict(x, train_id=np.arange(5000)))[111]), "配对方向")
    i, j = p.T
    labels = x["label"][i]
    g = np.isin(labels, [3, 7, 9])
    check(g.sum() == 33, "事后组")
    with np.load(panel008.PANEL/"panel.npz", allow_pickle=False) as f:
        odds = f["log_odds"]
        check(np.array_equal(y, f["Y"]), "新面板读出")
    err = float(abs(y+np.logaddexp(0, -odds)).max())
    ranks = [rankdata(v, axis=0) for v in (y, odds)]
    info = dict(checks008_sha256=PIN, max_error=err,
                tied_columns=[int((np.diff(np.sort(v, axis=0), axis=0) == 0).any(0).sum()) for v in ranks],
                rank_mismatch=int((ranks[0] != ranks[1]).any(0).sum()), decomposition={})
    check(err < 1e-12, "log odds 与主读出")
    summary = table(ROOT/"summary.csv")
    rows, delta = [], {}
    for panel, subsets, values in (("old", x["indices"], x["truth"].astype(float)),
                                   ("new", ix, y), ("new_odds", ix, odds)):
        z = freeze008.half(subsets, 5000)
        t = values[:, i]-values[:, j]
        results = {}
        for method in ("Out", "D10"):
            s = results[method] = support(z, x[method], values, p)[0]
            if panel != "new_odds":
                expected = [r for r in summary if r["panel"] == panel and r["metric"] == "S"
                            and r["scope"] in ("class", "all")]
                check(len(expected) == 11, "旧主表")
                for r in expected:
                    v = s if r["scope"] == "all" else s[labels == int(r["digit"])]
                    check(len(v) == int(r["n"]) and abs(float(r[method])-v.mean()) < 1e-13, "旧类均值")
            counts = z @ x[method].T
            parts, effects = decompose(counts[:, i]-counts[:, j], t, s, g)
            effects["signed_share"] = float(s[g].sum()/s.sum()) if s.sum() else None
            info["decomposition"][panel+"_"+method] = effects
            for row in parts:
                rows.append(dict(panel=panel, method=method, **row,
                                 **{k: v if row["digits"] == "379" else None for k, v in effects.items()}))
        if panel != "new_odds":
            delta[panel] = results["D10"]-results["Out"]
    old, new = delta.values()
    def top(a):
        return set(np.argsort(-abs(a), kind="stable")[:5])
    info.update(same_min=bool(old.argmin() == new.argmin()), top5_overlap=len(top(old) & top(new)),
                abs_share={k: float(abs(v).max()/abs(v).sum()) if abs(v).sum() else None
                           for k, v in delta.items()},
                net_new=float(new.min()/new.sum()) if new.sum() else None)
    return rows, info


if __name__ == "__main__":
    start = perf_counter()
    rows, info = closeout()
    dest = Path("runs/closeout009")
    dest.mkdir(exist_ok=False)
    write_rows(dest/"closeout008.csv", rows)
    write(dest/"check.json", info)
    print(info, perf_counter()-start)
