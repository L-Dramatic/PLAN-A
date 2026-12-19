"""第 006 轮。评估前固定原输入摘要、比较单位、阈值和掩码种子。"""
import argparse
from pathlib import Path

from basis004 import SEEDS
from capture_dattri import check, digest, write_json
from summarize_001 import read

TASK = "a37baa5454ef6b328ca4cbb9e329dee3a61838f747bedd8225889b8186d881f7"
PREVIOUS = "147e2b1df040b9ad1cce759dc6f76d2e3a4532a8b1f8f52b120e0cae25216405"
FIXED = 0.0821124447191488
ORDER = ("A101", "B101", "A102", "A103", "A104", "B102", "B103", "B104")
LOCK = Path("runs/frozen006/lock.json")


def mask_seed(r, model_id, d):
    check(r in range(2) and model_id in range(20) and d in range(10), "掩码坐标越界")
    return 600000 + 10000*r + 100*model_id + d


def spec():
    task = Path("reports/006/TASK.md")
    if not task.exists():
        task = Path("CODEX_NEXT.md")
    path = Path("reports/005/checks.json")
    check(digest(path) == PREVIOUS and digest(task) == TASK, "任务或上轮核验摘要变化")
    prev = read(path)
    check(prev["frozen"]["fixed"]["lambda64"] == FIXED, "固定常数")
    inputs = {k: {t: rec[t] for t in ("hashes", "run_sha256", "q_sha256", "qbar_sha256", "refs")}
              for k, rec in prev["runs"].items()}
    seeds = [mask_seed(r, i, d) for r in range(2) for i in range(20) for d in range(10)]
    check(len(set(seeds)) == 400 and set(inputs) == set(ORDER), "种子或集合")
    return dict(task_sha256=TASK, previous_sha256=PREVIOUS, fixed=FIXED, inputs=inputs,
                metadata=prev["runs"]["A101"]["metadata"], order=list(ORDER),
                groups={"A": list(range(10)), "B": list(range(10, 20))},
                kernel=dict(ensemble_id=list(range(10)), seeds=list(SEEDS), p=2048, formula="SS",
                            normalization="005", precision="float32", tf32=False, eval=True,
                            training=[500]*10, targets=[299], comparisons=["AA", "AB", "BA", "BB"]),
                dropout=dict(layers=["dropout1", "dropout2"], p=.1, training_only=True,
                             repeats=[0, 1], draws=10, rng="600000 + 10000*r + 100*global_model_id + d",
                             seed_once_before_first_batch=True, share_over_projection_seeds=True,
                             score="(mean K * mean Q).T", q="1-exp(-CE), per sample",
                             mean="ordered float32 running mean per 005",
                             D1="mean over models per d, pair same d, then average metrics",
                             D10="mean over d per model, then over models, then rank"),
                metrics=dict(same_label=True, top=10, tie="train_id ascending", lds="005",
                             panels=50, within=6, same=4, different=12, frequency_threshold=3,
                             swap="same seed, average the two edges, equal target and seed weights",
                             T="same-seed AA vs BB", min_abs_DQ_minus_DK=.5,
                             require_all_loo_same_strict_sign=True,
                             expected=[299, 298, 111], missing="pending",
                             gate="D10 vs original, all conditions in both repeats",
                             min_T_reduction=.5, different_strict_reduction=True,
                             max_lds_loss_each=.01, max_gap_loss_each_and_cross=.25))


def verify(path=LOCK):
    locked = read(path)
    check(locked == spec(), "冻结记录发生变化")
    return locked


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    out = p.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "lock.json", spec())
    verify(out / "lock.json")
    print(digest(out / "lock.json"))
