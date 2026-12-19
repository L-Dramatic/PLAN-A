"""第 005 轮 CPU 冻结。选择常数的函数只接收 A 的 40 个标量及其键。"""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from basis004 import SEEDS
from capture002 import array_hash
from capture_dattri import check, digest, write_json
from history005 import CHECKS_004, history
from si005 import COARSE, FINE, folds
from summarize_001 import read
from swap import write_rows

TASK_SHA = "1ad5ea2560500b7ae76bdc992b3124cbb2cd2effecf33ef83e800aba83c47402"
GATE = dict(fixed_extra_max=.25, lds_loss_max=.01, gap_loss_max=.25,
            conflict_lds=.01, conflict_lists=.5, required=[299, 298, 111])


def median_a(values):
    expected = {("A", s, j) for s in SEEDS for j in range(10)}
    check(len(values) == 40 and {key for key, _ in values} == expected, "A 组种子或检查点")
    x = np.array(sorted(v for _, v in values), dtype=np.float64)
    check(x.shape == (40,) and np.isfinite(x).all() and (x > 0).all(), "无效的 A 组 λ")
    return dict(lambda64=float((x[19] + x[20]) / 2), middle=x[19:21].tolist(),
                count=40, rule="arithmetic mean of order statistics 20 and 21, A only")


def calibration():
    path = Path("reports/004/checks.json")
    check(digest(path) == CHECKS_004, "004 摘要")
    public = read(path)["groups"]["A"]["runs"]
    inputs, sources = [], {}
    cost = 0.
    for seed in SEEDS:
        path = Path("runs/capture004") / f"A{seed}" / "diagnostics.json"
        rec = public[str(seed)]
        check(digest(path) == rec["diagnostics_sha256"], "A 组诊断变化")
        sources[str(seed)] = digest(path)
        inputs.extend([(("A", seed, r["ensemble_id"]), r["ridge"]["lambda64"]) for r in read(path)])
        cost += rec["methods"]["Ridge"]["spectrum_s"]
    return dict(median_a(inputs), source_sha256=sources, original_A_spectrum_s=cost)


def lock(data):
    task = Path("reports/005/TASK.md")
    if not task.exists():
        task = Path("CODEX_NEXT.md")
    check(digest(task) == TASK_SHA, "任务书改变")
    fixed = calibration()
    f = folds(data)
    meta = dict(task_sha256=TASK_SHA, fixed=fixed, fold_sha256=array_hash(f),
                target_sha256=array_hash(data["target_id"]), counts=np.bincount(f).tolist(),
                gate=GATE, grids={"SI": COARSE.tolist(), "SI-fine": FINE.tolist()})
    return f, meta


def verify_lock(folder, data):
    f, meta = lock(data)
    check(meta == read(folder / "lock.json") and np.array_equal(f, np.load(folder / "fold.npy")),
          "冻结值、折或规则有变")
    return f, meta


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    _, data, old = history()
    cpu_s = perf_counter() - start
    start = perf_counter()
    fixed = calibration()
    select_s = perf_counter() - start
    f, meta = lock(data)
    check(fixed == meta["fixed"], "常数核验")
    np.save(out / "fold.npy", f)
    write_json(out / "lock.json", meta)
    write_json(out / "timing.json", dict(cpu_s=cpu_s, cached_selection_s=select_s))
    write_rows(out / "cross_group.csv", old["cross"])
    print(fixed, meta["fold_sha256"], meta["counts"], cpu_s, select_s)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
