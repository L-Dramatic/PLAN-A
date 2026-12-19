"""全部完成后只读断点，生成不含逐例输出的公开摘要。"""
import argparse
from pathlib import Path
import numpy as np

from capture002 import array_hash
from capture_dattri import check, digest
from freeze007 import write
from freeze011 import LOCK, verified
from metrics011 import decision, omissions, opposite, pearson_pair, protocol, ratio
from swap import write_rows
from train011 import RUN, collect
from weights007 import describe


def signs(x):
    return dict(positive=int(sum(x > 0)), negative=int(sum(x < 0)), tie=int(sum(x == 0)))


def ranking(data, side, k):
    if data is None:
        return dict(A=None, B=None, delta=None, positive=0, negative=0, tie=0)
    rho, delta = data
    a, b = rho[:, side, k].mean(-1)
    z = delta[side, k]
    return dict(A=float(a), B=float(b), delta=float(z.mean()), **signs(z))


def reversals(d):
    i, j = np.triu_indices(len(d[0]), 1)
    def compare(a, b):
        return dict(global_mean=opposite(a.mean(1), b.mean(1)), target=opposite(a, b))
    return dict(CF=compare(*d), C=compare(d[0, i], d[0, j]), F=compare(d[1, i], d[1, j]))


def analyze(name, y, a, b):
    check(y.shape == (2, 12, 20, a.shape[1]), "配对不完整")
    stats = [protocol(z, a, b) for z in y]
    c, f = stats
    g = np.stack([s["g"] for s in stats])
    r = ratio(c["V"], f["V"])
    leave = omissions(g)
    data, first, info = pearson_pair(y, a, b, g)
    rows, repeats = [], []
    gap = {k: c[k]-f[k] for k in ("V", "shuffle", "covariance")}
    np.testing.assert_allclose(gap["V"], gap["shuffle"]+gap["covariance"], atol=1e-11)
    paired = g[0]-g[1]
    result = dict(R=r, omit=leave, V_C_minus_F=signs(c["v"]-f["v"]), gap=gap,
                  paired_difference=describe(paired.mean(0)),
                  paired_SE=describe(paired.std(0, ddof=1)/np.sqrt(len(paired))),
                  pearson=info, reversals=reversals(data[1]) if data is not None else None)
    for s, p in enumerate(stats):
        row = dict(readout=name, layout="CF"[s], repeats=12, deletions=20, targets=len(p["v"]),
                   G=float(p["g"].mean()), V=p["V"], R=r, V_shuffle=p["shuffle"],
                   covariance=p["covariance"], twice_upper=p["off"], cov_max_error=p["cov_error"])
        row.update({"V_"+k: v for k, v in describe(p["v"]).items() if k in ("median", "p10", "p90")})
        row.update(pearson_n=info["n"], mean_first_n=info["mean_n"])
        for k in range(12):
            repeats.append(dict(readout=name, layout="CF"[s], r=k, omit_R=leave[k],
                                G=float(g[s, k].mean()), pearson_n=info["n"], **ranking(data, s, k)))
        d = data[1][s] if data is not None else None
        row.update(A=None, B=None, delta=None, delta_sd=None, target_var=None, **signs(np.array([])))
        if d is not None:
            means = d.mean(1)
            x, z = data[0][:, s].mean((1, 2))
            row.update(A=float(x), B=float(z), delta=float(means.mean()), delta_sd=float(means.std(ddof=1)),
                       target_var=float(d.var(0, ddof=1).mean()), **signs(means))
        row.update({"first_"+k: v for k, v in ranking(first, s, 0).items()})
        rows.append(row)
    if name == "negative_log_odds":
        side, confirm = decision(r, leave, [x["target_var"] for x in rows], [x["delta_sd"] for x in rows])
        result["decision"] = dict(lower_variance=side, recommend_independent_panel=confirm)
    return rows, repeats, result


def main(out):
    lock, plan, tensors = verified()
    logs, values = collect(lock, plan, tensors)
    check(np.isfinite(values).all(), "读出异常，待定")
    rows, repeats, results = [], [], {}
    for name, y in zip(("negative_log_odds", "CE"), values, strict=True):
        sub, detail, results[name] = analyze(name, y[..., plan["mask"]], plan["a"], plan["b"])
        rows.extend(sub)
        repeats.extend(detail)
    out.mkdir(parents=True, exist_ok=False)
    write_rows(out/"summary.csv", rows)
    write_rows(out/"repeat.csv", repeats)
    training = dict(completed=len(logs), fits=sum(not v["config"]["reuse"] for v in logs),
                    initializations=len(set(lock.pop("init"))), within_repeat_verified=True,
                    failures=len(list(RUN.glob("*/failure.json"))),
                    pilot_seconds=[v["seconds"] for v in logs[:3]], seconds=sum(v["seconds"] for v in logs),
                    ce_error=max(v["error"] for v in logs),
                    logits_digest=array_hash(np.array([v["logits"] for v in logs], dtype="S64")))
    write(out/"checks.json", dict(frozen=lock, lock_sha256=digest(LOCK), training=training,
                                  results=results, csv_sha256={p.name:digest(p) for p in out.glob("*.csv")}))
    print(results["negative_log_odds"]["decision"], digest(out/"checks.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
