"""第 006 轮。读取八份完整核，复核两个对角，再构造互换。"""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from basis004 import SEEDS, bound, check_q
from capture002 import array_hash
from capture006 import score, validate
from capture_dattri import check, digest
from factorial002 import topk
from freeze006 import LOCK, ORDER, verify
from history006 import frequency, history
from prepare_mnist import BASE
from replay003 import alignment, evaluate
from summarize_001 import read
from swap import write_rows
from swap006 import analyze, association

ROOT = Path("runs/capture006")


def membership(binding):
    counts = {}
    for g in "AB":
        refs = binding["references"][g]
        total = np.zeros(5000, int)
        for m, want in zip(refs["model_ids"], refs["indices_sha256"]):
            p = BASE / "models_half" / str(m) / "indices.txt"
            check(digest(p) == want, "入样索引哈希")
            ids = np.loadtxt(p, dtype=int)
            check(ids.shape == (2500,) and len(np.unique(ids)) == 2500
                  and min(ids) >= 0 and max(ids) < 5000, "入样索引")
            total[ids] += 1
        counts[g] = total
    return counts


def load_kernels(root, binding, data, base):
    prior = read(Path("reports/005/checks.json"))
    kernels, q, records = {"A": {}, "B": {}}, {}, {}
    for name in ORDER:
        g, s = name[0], int(name[1:])
        folder = root / name
        rec = validate(folder, name, binding)
        old = read(Path("runs/capture004") / name / "diagnostics.json")
        logs = rec["checkpoints"]
        check(len(logs) == len(old) == 10 and all(
            a["j"] == b["ensemble_id"] == i and a["x_sha256"] == b["x_sha256"]
            and a["z_sha256"] == b["z_sha256"] and 0 <= a["residual"] <= .001
            for i, (a, b) in enumerate(zip(logs, old))), "投影或残差")
        with np.load(folder / "cache.npz", allow_pickle=False) as z:
            check(z["group"].item() == g and z["seed"].item() == s and all(
                np.array_equal(z[k], data[k]) for k in ("train_id", "target_id")), "核 ID 或种子错位")
            k, v = z["kbar"], z["qbar"]
            hashes = check_q(g, z["q"], v)
            check(all(val == rec[field] == prior["runs"][name][field] for field, val in hashes.items())
                  and k.shape == (299, 5000) and array_hash(k) == rec["k_sha256"]
                  and np.array_equal(q.setdefault(g, v), v), "核摘要或 Q 有变")
        same = alignment(evaluate(score(k, v), data), base[g][s])
        check(same == rec["replay"] and same["different"] == 0, "对角线与 005 不同")
        kernels[g][s] = k
        times = {key: sum(row[key] for row in logs) for key in
                 ("gradient_and_load_s", "projection_s", "gram_s", "solve_s")}
        records[name] = dict(run_sha256=digest(folder / "run.json"), k_sha256=rec["k_sha256"],
                             cache_sha256=rec["sha256"], replay=same, **hashes, **times,
                             max_residual=max(x["residual"] for x in logs), matched=len(logs),
                             elapsed_s=rec["elapsed_s"], peak_MiB=rec["peak_MiB"])
    return kernels, q, records


def crossed(kernels, weights, data):
    cells = {}
    for a in "AB":
        for b in "AB":
            group = cells[a+b] = {}
            for s in SEEDS:
                x = score(kernels[a][s], weights[b])
                ids, valid, ties = topk(x, data["train_id"], data["train_label"], data["label"])
                group[s] = dict(lists=ids, valid=valid, ties=ties, seed=s)
    return cells


def replay(root):
    verify()
    base, data, old = history()
    binding = bound()
    freq, stats, per = frequency(base, data)
    check(stats == old["frequency"], "原始频数")
    kernels, q, records = load_kernels(root, binding, data, base)
    cells = crossed(kernels, q, data)
    for g in "AB":
        for s in SEEDS:
            check(all(np.array_equal(cells[g+g][s][k], base[g][s][k])
                      for k in ("lists", "valid", "ties")), "四格对角")
    rows, audit, local = analyze(cells, per)
    if audit["decision"] == "Q":
        audit["association"] = association(cells, data, q["A"], q["B"], membership(binding))
    check(rows[0]["T"] == old["cross"]["cross_same"], "T 不符")
    info = dict(lock_sha256=digest(LOCK), history=old, kernels=records, swap=audit)
    return base, data, kernels, q, freq, rows, info, local


if __name__ == "__main__":
    from capture_dattri import write_json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, required=True)
    cfg = parser.parse_args()
    t0 = perf_counter()
    _, _, _, _, freq, rows, info, arrays = replay(cfg.captures)
    cfg.out.mkdir(parents=True, exist_ok=False)
    write_rows(cfg.out / "frequency.csv", freq)
    write_rows(cfg.out / "swap.csv", rows)
    write_json(cfg.out / "checks.json", info)
    np.savez_compressed(cfg.out / "swap.npz", **arrays)
    print(info["swap"]["decision"], info["swap"]["summary"]["all"]["main"], perf_counter()-t0)
