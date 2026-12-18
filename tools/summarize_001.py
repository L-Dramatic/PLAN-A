"""由本地第 001 轮产物重建公开汇总，不复制逐例数据和运行日志。"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from capture_dattri import check, digest
from swap import write_rows


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def table(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def compare_stable(root, stable, name):
    run = read(stable / name / "run.json")
    check(run["stable_logodds"] and run["mode"] == "trained", "wrong stability run")
    with np.load(root / name / "cache.npz") as x, np.load(stable / name / "cache.npz") as y:
        check(digest(stable / name / "cache.npz") == run["cache_sha256"], "cache changed")
        for field in ("target_id", "train_id", "truth", "indices", "explore"):
            check(np.array_equal(x[field], y[field]), field)
        check(x["explore"].all(), "exploration only")
        a, b = (d["official_lds"].astype(float) for d in (x, y))
        common = np.isfinite(a) & np.isfinite(b)
        return dict(method=name, n=len(a), valid_original=int(np.isfinite(a).sum()),
                    valid_stable=int(np.isfinite(b).sum()), common=int(common.sum()),
                    original_common=a[common].mean(), stable_common=b[common].mean(),
                    mean_absolute_change=abs(b[common]-a[common]).mean(),
                    stable_all_valid=np.nanmean(b),
                    stable_train_nonfinite=sum(t[0] for t in run["train_nonfinite_and_zero_grad_counts_per_model"]),
                    stable_explore_nonfinite=int(y["grad_nonfinite_count"].sum()))


def main(cfg):
    root, diag, out = cfg.root, cfg.diag, cfg.out
    swap = read(diag / "swap/summary.json")
    protocol = read(root / "protocol.json")
    check(not protocol["stable_logodds"], "official log odds required")
    summary, perms, stability, offsets, records = [], [], [], [], {}
    for row in table(diag / "summary.csv"):
        name = row["method"]
        data = read(diag / ("original_" + name) / "summary.json")
        check(data["input_sha256"] == swap["hashes"][name] == digest(root / name / "cache.npz"),
              "mixed cache versions")
        pairs = swap["methods"][name]
        own = data["all_targets"]["own"]
        full = {}
        if name != "cosine":
            run = read(root / name / "run.json")
            if name == "trained_1" and cfg.one_check:
                repeat = read(cfg.one_check / name / "run.json")
                check(run["cache_sha256"] == repeat["cache_sha256"], "recheck differs")
                run = repeat
            check(run["cache_sha256"] == data["input_sha256"], "run record differs")
            full = run["full_baseline"]
            records[name] = {key: run[key] for key in (
                "reference_sha256_or_init_seeds", "cache_sha256", "explore_zero_score_columns",
                "explore_nonfinite_score_columns", "train_nonfinite_and_zero_grad_counts_per_model",
                "explore_nonfinite_and_zero_grad_counts_per_model")}
            check(data["official_check"]["invalid_status_disagreements"] == 0, "validity differs")
        if name.startswith("trained_"):
            stability.append(compare_stable(root, cfg.stable, name))
        offset, = table(diag / f"offset_{name}.csv")
        offsets.append(dict(method=name, **offset))
        p = table(diag / f"permuted_{name}.csv")
        check(p[0]["seed"] == "original" and abs(float(p[0]["D"]) - pairs["D"]) < 1e-12,
              "unpermuted score differs")
        check([int(x["seed"]) for x in p[1:]] == list(range(12000,12032)), "wrong seeds")
        check(all(int(x["used"]) == pairs["used"] for x in p), "changed pair set")
        perms.extend(dict(method=name, **x) for x in p[1:])
        summary.append(dict(method=name, full_valid=full.get("valid"), full_mean=full.get("mean"),
            explore_n=data["explore_targets"], explore_valid=own["valid"], explore_mean=own["mean"],
            one_way_n=row["original_joint_targets"], own=row["original_own"],
            same=row["original_same"], cross=row["original_cross"], pairs=pairs["used"],
            pair_own=pairs["own"], pair_swap=pairs["swap"], D=pairs["D"],
            negative_D=pairs["negative_D"], centered_D=row["centered_D"],
            perm_own=row["perm_own"], perm_D=row["perm_D"], top10_kept=row["top10_kept"],
            max_error=row["official_max_error"]))
    count = swap["methods"]["_class_count"]
    summary.append(dict(method="class_count", pairs=count["used"], pair_own=count["own"],
                        pair_swap=count["swap"], D=count["D"], negative_D=count["negative_D"]))
    out.mkdir(parents=True, exist_ok=False)
    for key, rows in (("summary", summary), ("permutations", perms), ("offsets", offsets),
                      ("stability", stability)):
        write_rows(out / (key + ".csv"), rows)
    checks = dict(protocol=protocol, runs=records,
        eligible_pairs=swap["eligible_pairs"], joint_pairs=swap["joint_pairs"],
        audit=read(cfg.audit / "audit.json"), stable_audit=read(cfg.stable_audit / "audit.json"))
    (out / "checks.json").write_bytes(
        (json.dumps(checks, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["root", "diag", "audit", "stable", "stable-audit", "out"]:
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--one-check", type=Path)
    main(p.parse_args())
