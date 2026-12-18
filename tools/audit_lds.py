"""只读探索缓存，逐子集复核一个目标，区分求和精度和评分口径。"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

from capture_dattri import check, digest, write_json
from diagnose_lds import load, norm_ranks
from swap import sums, write_rows


def evaluate(path, out):
    import torch

    run = json.loads((path.parent / "run.json").read_text(encoding="utf-8"))
    check(digest(path) == run["cache_sha256"], "cache changed")
    d = load(path)
    score, ix, z, official = (d[key] for key in ("score", "indices", "truth", "official_lds"))
    check(np.isfinite(score).all() and np.isfinite(z).all(), "nonfinite scores or truth")
    pred = sums(score, ix)
    # 与作者同样的 CPU torch 求和次序。只对探索目标做逐列检查。
    rows = torch.from_numpy(np.ascontiguousarray(score.T))
    native = torch.stack([rows[:, subset].sum(dim=1) for subset in torch.from_numpy(ix)]).numpy()
    y = norm_ranks(z)[0]
    rho = (norm_ranks(pred)[0] * y).sum(axis=0)
    ref = (norm_ranks(native)[0] * y).sum(axis=0)
    check(np.array_equal(np.isfinite(ref), np.isfinite(official)), "validity mismatch")
    valid = np.isfinite(official)
    check(valid.any(), "no valid targets")
    # 事先按测试 ID 选取首个两种求和均有效的探索列，不按相关系数大小筛选。
    eligible = np.flatnonzero(valid & np.isfinite(rho))
    j = eligible[d["target_id"][eligible].argmin()]
    direct = np.array([math.fsum(float(score[k, j]) for k in subset) for subset in ix])
    independent = float(spearmanr(direct, z[:, j]).statistic)
    check(abs(independent - rho[j]) < 1e-12, "rank correlation mismatch")
    ranks = rankdata(pred, axis=0)
    changed = (ranks != rankdata(native, axis=0)).any(axis=0)
    # 相邻间隔若不超过两倍该列的最大实测求和偏差，视为可能受舍入影响。
    delta = abs(pred - native).max(axis=0)
    gap = np.diff(np.sort(pred, axis=0), axis=0)
    near = (gap > 0) & (gap <= 2 * delta)
    write_rows(out / (path.parent.name + "_target.csv"), [
        dict(subset=i, target_id=d["target_id"][j], torch_sum=native[i, j],
             float64_sum=pred[i, j], fsum=direct[i], truth=z[i, j],
             pred_rank=ranks[i, j], truth_rank=rankdata(z[:, j])[i])
        for i in range(len(ix))])
    return dict(
        n=len(official), valid=int(valid.sum()), finite_truth=int(np.isfinite(z).sum()),
        truth_max=float(z.max()), truth_min=float(z.min()),
        truth_tied_columns=int((np.diff(np.sort(z, axis=0), axis=0) == 0).any(axis=0).sum()),
        max_torch_lds_error=float(abs(ref[valid] - official[valid]).max()),
        max_sum_roundoff=float(delta.max()), near_gap_columns=int(near.any(axis=0).sum()),
        ties64_columns=int((gap == 0).any(axis=0).sum()),
        rank_changed_columns=int(changed.sum()),
        first_valid_id=int(d["target_id"][j]), subsets=len(ix),
        first_valid_rho=independent, first_valid_official=float(official[j]),
        first_valid_max_fsum_error=float(abs(pred[:, j] - direct).max()),
        first_valid_max_torch_error=float(abs(native[:, j] - direct).max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    cfg = parser.parse_args()
    files = sorted(cfg.root.glob("*/run.json"))
    check(files, "no runs")
    cfg.out.mkdir(exist_ok=False, parents=True)
    result = {f.parent.name: evaluate(f.parent / "cache.npz", cfg.out) for f in files}
    write_json(cfg.out / "audit.json", result)


if __name__ == "__main__":
    main()
