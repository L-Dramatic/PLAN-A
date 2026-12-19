"""先回放 D10 与 Out，再锁定所有名单、分数和旧面板。此脚本不打开新面板。"""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from capture002 import array_hash
from capture006 import score
from capture_dattri import check, digest
import freeze006
from freeze007 import inputs, write
from metrics004 import SEEDS, PAIRS, locked_pairs
from metrics006 import group_metrics, SAME, DIFFERENT
from replay003 import evaluate
from summarize006 import load_forward
from summarize_001 import read, table
from weights007 import controls, describe

TASK = "85ce18db7a46f0ab9e8dd4b6da47b0481ad3ee1118f848f659d8e878f2cfb676"
CHECKS = "b185c5024f747626a07ee6fcb37bf1a8456f5ab8ddec24c4733c7f312454bc6a"
FROZEN = Path("runs/frozen008")
PLAN = dict(arms=["Out", "D10_r0", "D10_r1"], order="arm, AB, seed", seeds=list(SEEDS),
            selection="same label, score desc ID asc, average indicators after top10",
            new_models=[20, 49], readout="negative CE, float32 logits / float64 log_softmax",
            S="2 sample covariance of paired differences, all 111",
            lds="all attribution scores, common valid targets, average ranks",
            gate="D10-Out LDS positive first, strict >2SE and strict sign all deletions",
            reverse="S delta negative stable, Out positive, complete pairs agree, old S delta negative")


def half(indices, width):
    a = np.asarray(indices)
    check(a.ndim == 2 and a.shape[1]*2 == width and a.dtype.kind in 'iu' and
          a.min() >= 0 and a.max() < width and (np.diff(np.sort(a), axis=1) > 0).all(), "半集 ID")
    z = np.zeros((len(a), width), bool)
    z[np.arange(len(a))[:, None], a] = True
    return z


def indicators(lists, width):
    n, t, k = lists.shape
    check(n and lists.dtype.kind in 'iu' and lists.min() >= 0 and lists.max() < width
          and (np.diff(np.sort(lists), axis=-1) > 0).all(), "名单重复或越界")
    w = np.zeros((t, width))
    for rows in lists:
        w[np.arange(t)[:, None], rows] += 1
    check((w.sum(1) == n*k).all(), "入选次数")
    return w/n


def direct(lists):
    out, d = lists[:8], lists[8:]
    a = out[np.arange(16) % 8]
    same = d[..., :, None] == a[..., None, :]
    dist = 10 - same.any(-1).sum(-1)
    da, ad = ~same[:, :, 0, :].any(-1), ~same[:, :, :, 0].any(-1)
    rows = []
    for rep in (-1, 0, 1):
        for group in ("AB", "A", "B"):
            for seed in (0, *SEEDS):
                keep = [i for i in range(16) if (rep < 0 or i//8 == rep)
                        and "AB"[i//4 % 2] in group and (not seed or SEEDS[i%4] == seed)]
                x, f, b = dist[keep], da[keep], ad[keep]
                rows.append(dict(repeat=rep, group=group, seed=seed, comparisons=x.size,
                                 identical=int((x == 0).sum()), rate=float((x == 0).mean()),
                                 mean=float(x.mean()), p90=float(np.quantile(x, .9)), worst=int(x.max()),
                                 D10_lost=int(f.sum()), Out_lost=int(b.sum()),
                                 bidirectional=float((f.mean()+b.mean())/2)))
    return rows, dict(changes=dist, d_lost=da, out_lost=ad)


def historical(runs, pairs, arm):
    lists = {g: {s: runs[g][s]["lists"] for s in SEEDS} for g in "AB"}
    a, b = lists.values()
    v = {}
    for g, x in lists.items():
        v["lds_"+g] = np.mean([r["rho"][r["ok"]] for r in runs[g].values()])
        v["within_"+g], v["same_"+g], v["swap_"+g], v["gap_"+g] = group_metrics(x, x, PAIRS, pairs)
    v["T"], v["same_cross"], v["swap_cross"], v["gap_cross"] = group_metrics(a, b, SAME, pairs)
    v["cross_different"] = group_metrics(a, b, DIFFERENT, pairs)[0]
    for key, x, y in (("first_A_to_B", a, b), ("first_B_to_A", b, a)):
        v[key] = np.mean([~(x[s][:, :1] == y[s]).any(1) for s in SEEDS])
    v["first_both"] = (v["first_A_to_B"] + v["first_B_to_A"])/2
    if arm == "Out":
        row, = [r for r in table(Path("reports/007/summary.csv")) if r["method"] == arm
                and r["comparison"] == "three" and r["scope"] == "all"]
        row.update(first_A_to_B=row["T_forward"], first_B_to_A=row["T_reverse"], first_both=row["T_drop1"])
    else:
        row, = [r for r in table(Path("reports/006/summary.csv"))
                if r["method"] == "D10" and r["r"] == arm[-1] and r["d"] == "10"]
    check([int(row["n_"+k]) for k in ("lists", "lds", "pairs")] == [299, 298, 111], "旧分母")
    v = {k: float(np.mean(x)) for k, x in v.items()}
    for k in v:
        check(abs(v[k]-float(row[k])) < 1e-12, arm+" 旧值不符 "+k)
    return v


def select():
    task = Path("reports/008/TASK.md")
    public = Path("reports/007")
    check(digest(task if task.exists() else "CODEX_NEXT.md") == TASK
          and digest(public/"checks.json") == CHECKS, "任务或摘要")
    c7, c6 = read(public/"checks.json"), read(Path("reports/006/checks.json"))
    for key, root in (("script", Path("tools")), ("csv", public)):
        for f, sha in c7[key+"_sha256"].items():
            check(digest(root/f) == sha, f)
    lock, perm, _, data, kernels, original, h, q = inputs()
    prev = Path("runs/frozen007")
    check(lock == c7["frozen"] == read(prev/"lock.json") and digest(prev/"lock.json") == c7["lock_sha256"]
          and np.array_equal(perm, np.load(prev/"permutations.npy")), "007 绑定")
    spec = freeze006.verify()
    check(spec == c6["frozen"] and spec["fixed"] == 0.0821124447191488
          and spec["groups"] == {"A": list(range(10)), "B": list(range(10, 20))}
          and digest(freeze006.LOCK) == c6["lock_sha256"], "006 配置")
    weights, log = load_forward(Path("runs/forward006"), c6["kernels"], data, spec)
    check(log == c6["forward"], "旧掩码顺序")
    out = {g: controls(q[g], h[g], original[g])[1] for g in "AB"}
    check({g: array_hash(x) for g, x in out.items()} == c7["metrics"]["Out"]["weights_sha256"], "Out")
    pairs = locked_pairs(data)[111]
    items = {k: data[k] for k in ("target_id", "train_label", "label", "indices", "truth")}
    items.update(pairs=pairs, reference=np.vstack(list(h.values())))
    half(data["indices"], 5000)
    check(np.array_equal(data["train_id"], np.arange(5000)), "训练顺序")
    old, records, scores, lists, rhos = {}, {}, [], [], []
    for arm, w in zip(PLAN["arms"], (out, weights[0, 10], weights[1, 10]), strict=True):
        runs = {"A": {}, "B": {}}
        for g in "AB":
            for s in SEEDS:
                x = runs[g][s] = evaluate(score(kernels[g][s], w[g]), data)
                check(x["valid"].all() and np.array_equal(x["ok"], np.ptp(data["truth"], 0) > 0)
                      and x["ok"].sum() == 298, "旧有效分母")
                name = f"{g}{s}"
                check(array_hash(kernels[g][s]) == lock["kernels"][name]["k_sha256"], "K")
                scores.append(x["score"])
                lists.append(x["lists"])
                rhos.append(x["rho"])
                records[arm+"_"+name] = dict(q=array_hash(w[g]), score=array_hash(x["score"]),
                                               lists=array_hash(x["lists"]), ties=int(x["ties"].sum()))
        old[arm] = historical(runs, pairs, arm)
    items.update(scores=np.stack(scores), lists=np.stack(lists), rho=np.stack(rhos))
    rows, raw = direct(items["lists"])
    items.update(raw)
    check(rows[0]["identical"] < rows[0]["comparisons"], "名单完全相同，停止")
    wo, wd = (indicators(a, 5000) for a in (items["lists"][:8], items["lists"][8:]))
    items.update(Out=wo, D10=wd, delta=wd-wo, half_l1=abs(wd-wo).sum(1)/2)
    check(not (wd-wo).sum(1).any(), "差矩阵")
    return items, dict(plan=PLAN, task_sha256=TASK, checks007_sha256=CHECKS, inputs=lock,
                       groups=spec["groups"], forward_sha256=log["run_sha256"], records=records,
                       historical=old, direct=rows[0], difference=describe(items["half_l1"]),
                       arrays={k: array_hash(v) for k, v in items.items()})


def load():
    lock = read(FROZEN/"lock.json")
    check(lock["task_sha256"] == TASK and lock["plan"] == PLAN and
          digest(__file__) == lock["script_sha256"], "冻结脚本或方案")
    with np.load(FROZEN/"selection.npz", allow_pickle=False) as a:
        items = dict(a)
    check({k: array_hash(v) for k, v in items.items()} == lock["arrays"], "冻结数组")
    return items, lock


if __name__ == "__main__":
    start = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=FROZEN)
    dest = parser.parse_args().out
    arrays, lock = select()
    dest.mkdir(parents=True, exist_ok=False)
    np.savez(dest/"selection.npz", **arrays)
    write(dest/"lock.json", dict(lock, script_sha256=digest(__file__)))
    print(lock["direct"], lock["difference"], digest(dest/"lock.json"), perf_counter()-start)
