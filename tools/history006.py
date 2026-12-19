"""第 006 轮离线复核。固定第 005 轮 Fixed-A，不重新比较选参方法。"""
import argparse
from itertools import product
import json
from math import comb
from pathlib import Path
from time import perf_counter

import numpy as np

from basis004 import SEEDS, SS, bound, check_q, verify_meta
from capture002 import FIELDS
from capture_dattri import check, digest
from freeze005 import verify_lock
from history005 import cross_group
from metrics004 import locked_pairs, projections, retained_pairs, scopes
from metrics005 import averages
from replay003 import evaluate
from summarize_001 import read, table
from summarize005 import validate_log
from swap import mean, write_rows


PUBLIC = Path("reports/005")
ROOT = Path("runs/capture005")
FROZEN = Path("runs/frozen005")
CHECKS_005 = "147e2b1df040b9ad1cce759dc6f76d2e3a4532a8b1f8f52b120e0cae25216405"
CELLS = tuple(product(range(5), repeat=2))


def bound_from_hits(n, wa, wb, cross):
    """只依赖交集总量。逐一核对 25 个可能的频数组合，向上取整得到两方向合计下界。"""
    for a, b in CELLS:
        lhs = 2 * (comb(a, 2) + comb(b, 2)) - a - b - a*b
        check(lhs <= 8 * int(abs(a-b) >= 3), "逐格下界不成立")
    numerator = 2 * (wa + wb) - 80*n - cross
    return dict(sum_a_plus_b=80*n, within_A=wa, within_B=wb, cross=cross,
                numerator=numerator, lower_bound=max(0, (numerator + 7)//8))


def public_bound(row):
    """从原精度的 005 跨组表恢复整数交集数，不直接使用报告中的四舍五入值。"""
    n = int(row["n_lists"])
    check(tuple(int(row[k]) for k in ("within_pairs_each", "same_pairs", "different_pairs"))
          == (6, 4, 12), "种子对分母不符")

    def hits(key, pairs):
        x = (10 - float(row[key])) * pairs * n
        check(abs(x - round(x)) <= 1.e-7, "请使用原精度的交集数据")
        return round(x)

    return bound_from_hits(n, hits("within_A", 6), hits("within_B", 6),
                           hits("cross_same", 4) + hits("cross_different", 12))


def counts(base, data):
    """返回两组逐目标、逐训练 ID 入选次数。无效目标在两组均标为 -1。"""
    train, target = data["train_id"], data["target_id"]
    tl, label = data["train_label"], data["label"]
    n = len(target)
    check(train.shape == tl.shape == (len(train),) and np.array_equal(train, np.arange(len(train)))
          and target.shape == label.shape == (n,) and len(np.unique(target)) == n
          and data["explore"].shape == (n,) and data["explore"].all(), "训练或探索目标未对齐")
    check(set(base) == {"A", "B"} and all(set(base[g]) == set(SEEDS) for g in base),
          "需要两组各四个投影")
    common = np.ones(n, bool)
    output = {}
    for g, group in base.items():
        c = output[g] = np.zeros((n, len(train)), dtype=np.int16)
        for seed, x in group.items():
            check(x.get("group", g) == g and x.get("seed", seed) == seed
                  and np.array_equal(x.get("target_id", target), target), "组别、种子或 ID 错位")
            ok = x["valid"]
            check(ok.shape == (n,) and ok.dtype == bool and x["lists"].shape == (n, 10),
                  "名单或掩码形状")
            ids = x["lists"][ok]
            check(ids.dtype.kind in "iu" and (ids >= 0).all() and (ids < len(train)).all()
                  and not (np.diff(np.sort(ids, axis=1), axis=1) == 0).any()
                  and (tl[ids] == label[ok, None]).all(), "候选重复、越界或不同类")
            c[np.flatnonzero(ok)[:, None], ids] += 1
            common &= ok
    for c in output.values():
        check((c[common].sum(1) == 40).all(), "每目标各组应入选 40 张次")
        c[~common] = -1
    return output


def frequency(base, data):
    """仅同类候选进入 5×5 表。组合按目标和训练 ID 计，图像数只按训练 ID 去重。"""
    c = counts(base, data)
    a, b = c["A"], c["B"]
    valid = a[:, 0] >= 0
    same = data["label"][:, None] == data["train_label"]
    candidates = valid[:, None] & same
    hist = np.bincount(5*a[candidates] + b[candidates], minlength=25).reshape(5, 5)
    rows = [dict(a=i, b=j, count=int(hist[i, j])) for i, j in CELLS]
    n = int(valid.sum())

    def total(fn):
        return sum(fn(i, j)*int(hist[i, j]) for i, j in CELLS)

    bound = bound_from_hits(n, total(lambda i, j: comb(i, 2)), total(lambda i, j: comb(j, 2)),
                            total(lambda i, j: i*j))
    directions = {f"{i}_{j}": int(hist[i, j]) for i, j in CELLS if abs(i-j) >= 3}
    flagged = candidates & (abs(a-b) >= 3)
    per_target = flagged.sum(1)
    per_target[~valid] = -1
    per_train = flagged.sum(0)
    ge3, top = int(per_train.sum()), int(np.sort(per_train)[-10:].sum())
    check(total(lambda i, j: i+j) == bound["sum_a_plus_b"] and bound["lower_bound"] <= ge3
          and sum(directions.values()) == ge3, "频数矩或极端组合计数不符")
    stats = dict(targets=n, candidates=int(hist.sum()), ge3=ge3,
                 affected=int((per_target > 0).sum()), mean=mean(per_target[valid]),
                 p90=float(np.quantile(per_target[valid], .9)) if n else None,
                 unique_train=int(np.count_nonzero(per_train)), top10_count=top,
                 top10_share=top/ge3 if ge3 else None, directions=directions, bound=bound)
    return rows, stats, per_target


def within_group(g, group, pairs):
    """从 Fixed-A 的原分直接重算第 005 轮组内表，核对各口径及所有投影子集。"""
    valid = np.logical_and.reduce([x["valid"] for x in group.values()])
    ok = np.logical_and.reduce([x["ok"] for x in group.values()])
    kept = retained_pairs(pairs, valid)
    v = projections(group, valid, ok, {111: kept})
    rows = [r for r in table(PUBLIC / "summary.csv") if r["group"] == g
            and r["comparison"] == "four" and r["method"] == "Fixed-A"]
    checks = {}
    for scope, seeds, _ in (*scopes(), *(("seed", (s,), None) for s in SEEDS)):
        row, = [r for r in rows if r["scope"] == scope and list(map(int, r["seeds"].split())) == list(seeds)]
        m = averages(v, seeds)
        values = dict(n_lists=int(valid.sum()), n_lds=int(ok.sum()), n_pairs=len(kept),
                      **{k: mean(y) for k, y in m.items()})
        check(all(row[k] == ("" if x is None else str(x)) for k, x in values.items()),
              f"第 005 轮组内表不符 {g} {scope} {seeds}")
        if scope == "all":
            checks = values
    return dict(checks, checked_rows=len(rows))


def history():
    """先核对第 005 轮公开记录、权重包与训练半集，再验证并读取八份固定参数缓存。"""
    check(digest(PUBLIC / "checks.json") == CHECKS_005, "第 005 轮摘要有变")
    old = read(PUBLIC / "checks.json")
    for folder, hashes in ((PUBLIC, old["csv_sha256"]), (Path("tools"), old["script_sha256"])):
        for name, expected in hashes.items():
            check(digest(folder / name) == expected, f"第 005 轮文件改变 {name}")
    binding = bound()
    with np.load(SS, allow_pickle=False) as z:
        data = {k: z[k] for k in FIELDS}
    pairs = locked_pairs(data)[111]
    fold, meta = verify_lock(FROZEN, data)
    check(meta == old["frozen"] and digest(FROZEN / "lock.json") == old["lock_sha256"]
          and meta["fixed"]["lambda64"] == 0.0821124447191488, "固定参数或折改变")
    records = {}
    for g, s in product("AB", SEEDS):
        name = f"{g}{s}"
        folder, pin = ROOT / name, old["runs"][name]
        rec = read(folder / "run.json")
        verify_meta(rec, g, s, 2048, binding)
        check(digest(folder / "run.json") == pin["run_sha256"] and not rec["tf32"]
              and rec["lock_sha256"] == old["lock_sha256"]
              and rec["script_sha256"] == old["script_sha256"]["capture005.py"]
              and rec["si_sha256"] == old["script_sha256"]["si005.py"]
              and set(rec["hashes"]) == {"cache.npz", "diagnostics.json", "selection.json"}
              and all(digest(folder / k) == v for k, v in rec["hashes"].items()), "采集记录不符 " + name)
        prior = old["history"]["groups"][g]["runs"][str(s)]
        check(digest(Path("runs/capture004") / name / "diagnostics.json") == prior["diagnostics_sha256"]
              and all(rec[k] == prior[k] for k in ("q_sha256", "qbar_sha256")), "投影或 Q 来源不符")
        _, _, audit = validate_log(folder, name, meta, rec)
        check(dict(rec, run_sha256=pin["run_sha256"], **audit) == pin, "诊断摘要不符 " + name)
        records[name] = dict(run_sha256=pin["run_sha256"], **rec["hashes"])
    base = {"A": {}, "B": {}}
    for g, s in product("AB", SEEDS):
        name = f"{g}{s}"
        with np.load(ROOT / name / "cache.npz", allow_pickle=False) as z:
            check(z["group"].item() == g and z["seed"].item() == s and np.array_equal(z["fold"], fold)
                  and all(np.array_equal(z[k], data[k]) for k in ("train_id", "target_id")),
                  "第 005 轮 ID、折或种子改变 " + name)
            q = check_q(g, z["q"], z["qbar"])
            check(all(old["runs"][name][k] == v for k, v in q.items()), "Q 核验 " + name)
            score = z["Fixed-A"]
            check(score.shape == (5000, 299) and score.dtype == np.float32, "分数形状或精度")
            base[g][s] = evaluate(score, data)
    within = {g: within_group(g, base[g], pairs) for g in base}
    cross, = cross_group({g: {"Fixed-A": base[g]} for g in base})
    row, = [r for r in table(PUBLIC / "cross_group.csv") if r["method"] == "Fixed-A"]
    check({k: str(v) for k, v in cross.items()} == row, "第 005 轮跨组表不符")
    _, freq, _ = frequency(base, data)
    lower = public_bound(row)
    check(freq["targets"] == 299 and lower == freq["bound"] and lower == dict(
        sum_a_plus_b=23920, within_A=15600, within_B=15525, cross=30423,
        numerator=7907, lower_bound=989), "公开表与频数矩不符")
    return base, data, dict(checks_005_sha256=CHECKS_005, runs=records, within=within,
                            cross=cross, frequency=freq)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    start = perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    check(not any(out.iterdir()), "请使用新目录")
    base, data, audit = history()
    rows, _, local = frequency(base, data)
    write_rows(out / "frequency.csv", rows)
    np.save(out / "ge3.npy", local)
    (out / "checks.json").write_bytes(
        (json.dumps(audit, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())
    print(f"历史复核 {perf_counter() - start:.3f} 秒", audit["frequency"])
