"""第 007 轮。只读回放原始名单，核对入样矩阵并冻结规则与置换顺序。"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from basis004 import SEEDS, bound
from capture002 import array_hash
from capture_dattri import check, digest
from history006 import counts
from prepare_mnist import BASE
from replay006 import ROOT, membership, replay
from summarize_001 import read, table

TASK = "9021b3b56782468d2a1b818e00ac4259ae4d2eb82ae82c88547c4cec66841ae6"
OLD = "5a8f91e2b55494219ff8c46207db9dc500050594166d031ef8e75cc59d110b4b"
PUBLIC = Path("reports/006")
GATE = dict(min_gain=.5, strict_loo=True, strict_different=True, strict_wins=95,
            lds_loss=.01, gap_loss=.25, out_extra=.25, required=[299, 298, 111])
RULES = dict(primary="Balanced - Original", replacement="Out - Balanced",
             weights=["cached qbar", "half in + half out", "out"],
             fallback="both use qbar at 0/10 and 10/10, Balanced uses qbar at 5/10",
             precision="float64 conditionals, float32 score, 006 rank and LDS",
             comparisons="fixed K, same-seed DQ T + four omissions, unequal seeds T, two LDS, three gaps",
             shuffle="Generator(PCG64(7007)), 99 pairs A then B, H[permutation(10)] only",
             gate=GATE)


def write(path, obj):
    path.write_bytes((json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True,
                                 indent=2) + "\n").encode())


def permutations():
    rng = np.random.Generator(np.random.PCG64(7007))
    return np.array([[rng.permutation(10) for _ in "AB"] for _ in range(99)], dtype=np.uint8)


def matched(rows, expected):
    check(len(rows) == len(expected) and all(
        {k: "" if v is None else str(v) for k, v in x.items()} == y
        for x, y in zip(rows, expected)), "原表未复原")


def check_axes(ids, q, train, target, expected, data):
    check(ids == expected["model_ids"] and q.shape == (10, 5000)
          and q.dtype == np.float32 and array_hash(q) == expected["q_sha256"]
          and np.array_equal(train, data["train_id"]) and np.array_equal(target, data["target_id"]),
          "模型顺序、逐模型 q 或双 ID 错位")


def bind_group(g, refs, totals, prior, data):
    models = list(range(0 if g == "A" else 10, 10 if g == "A" else 20))
    h = np.zeros((10, 5000), bool)
    for j, i in enumerate(models):
        p = BASE / "models_half" / str(i) / "indices.txt"
        check(digest(p) == refs["indices_sha256"][j], "模型入样索引变化")
        ids = np.loadtxt(p, dtype=int)
        check(ids.shape == (2500,) and np.unique(ids).size == 2500 and ids.min() >= 0
              and ids.max() < 5000, "半集索引")
        h[j, ids] = True
    check(np.array_equal(h.sum(0), totals), "入样次数变化")
    q = None
    for s in SEEDS:
        name = f"{g}{s}"
        pin = prior["kernels"][name]
        with np.load(ROOT / name / "cache.npz", allow_pickle=False) as z:
            v = z["q"]
            check_axes(models, v, z["train_id"], z["target_id"], dict(refs, **pin), data)
            check(q is None or np.array_equal(q, v), "q 随投影变化")
            q = v
    return h, q


def old_counts(base, data, totals):
    by = counts(base, data)
    diff = by["A"] - by["B"]
    delta = totals["A"] - totals["B"]
    pos, neg = diff >= 3, diff <= -3
    a, b = pos.any(0), neg.any(0)
    keep = (a ^ b) & (delta != 0)
    out = dict(combinations=int((pos | neg).sum()), equal=int(((pos | neg) & (delta == 0)).sum()),
               A_less=int((pos & (delta < 0)).sum()), B_less=int((neg & (delta > 0)).sum()),
               unique=int((a | b).sum()), both_signs=int((a & b).sum()), unique_kept=int(keep.sum()),
               unique_match=int((keep & ((a & (delta < 0)) | (b & (delta > 0)))).sum()),
               four_zero=int((diff == 4).sum()), zero_four=int((diff == -4).sum()))
    check(list(out.values()) == [1583, 196, 557, 537, 605, 41, 477, 365, 527, 528], "历史方向计数")
    return out


def inputs():
    path = Path("reports/007/TASK.md")
    if not path.exists():
        path = Path("CODEX_NEXT.md")
    check(digest(path) == TASK and digest(PUBLIC / "checks.json") == OLD, "任务或 006 摘要变化")
    prior = read(PUBLIC / "checks.json")
    for folder, key in ((PUBLIC, "csv_sha256"), (Path("tools"), "script_sha256")):
        for name, sha in prior[key].items():
            check(digest(folder / name) == sha, "历史文件改变 " + name)
    base, data, kernels, original, freq, swaps, info, _ = replay(ROOT)
    check(all(info[k] == prior[k] for k in info), "006 运行记录、核或互换摘要不符")
    matched(freq, table(PUBLIC / "frequency.csv"))
    matched(swaps, table(PUBLIC / "swap.csv"))
    r = swaps[0]
    check([r[k] for k in ("T", "DQ", "DK")] == [3.6471571906354514, 3.0301003344481607,
          1.8862876254180603] and r["observations"] == 1196
          and info["swap"]["summary"]["all"]["first_drops"]["AA_BB"] == [104, 103], "基线")
    binding = bound()
    totals = membership(binding)
    h, q = {}, {}
    for g in "AB":
        h[g], q[g] = bind_group(g, binding["references"][g], totals[g], prior, data)
        check(info["history"]["within"][g]["lds"] == float(table(PUBLIC / "summary.csv")[0]["lds_"+g]),
              "原始 LDS")
    perm = permutations()
    hashes = {k: {n: v for n, v in a.items() if n.endswith("sha256")} for k, a in info["kernels"].items()}
    lock = dict(task_sha256=TASK, checks006_sha256=OLD, kernels=hashes, metadata=binding["metadata_sha256"],
                H_sha256={g: array_hash(h[g]) for g in "AB"}, fixed=prior["frozen"]["fixed"],
                rules=RULES, rules_sha256=array_hash(np.frombuffer(json.dumps(RULES, sort_keys=True).encode(), "u1")),
                permutation_sha256=array_hash(perm), baseline=old_counts(base, data, totals))
    return lock, perm, base, data, kernels, original, h, q


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    start = perf_counter()
    lock, perm, *_ = inputs()
    out.mkdir(parents=True, exist_ok=False)
    write(out / "lock.json", lock)
    np.save(out / "permutations.npy", perm)
    print(lock["baseline"], digest(out / "lock.json"), perf_counter()-start)
