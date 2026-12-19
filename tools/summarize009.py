"""在冻结的 299 个探索目标上复算官方 Pearson 及条件距离。"""
import argparse
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np

from capture002 import array_hash
from capture_dattri import check, digest
from closeout009 import closeout
from freeze007 import write
from freeze009 import CLOSE, LOCK, LOO, SHA, inputs
from metrics009 import (LAGS, decide, diagnostics, measure, pearson, permutation,
                        restrict, standard, valid)
from summarize_001 import read
from swap import write_rows
from weights007 import describe


def aligned(ids):
    import torch
    for file, sha in SHA.items():
        check(digest(LOO/file) == sha, file)
    kwargs = dict(map_location="cpu", weights_only=True, mmap=True)
    raw = torch.load(LOO/"indices_loo.pt", **kwargs).numpy()
    order = permutation(raw, 5000)
    identity = np.array_equal(order, np.arange(5000))
    print("删除编号原序恒等", identity, "类型", raw.dtype, flush=True)
    mapped = torch.load(LOO/"target_values_loo.pt", **kwargs)
    selected = restrict(mapped, ids)
    del mapped
    check(tuple(selected.shape) == (5000, 299), "切片")
    y = selected.numpy()
    check(np.array_equal(y[order][raw.astype(int)], y, equal_nan=True), "逆置换")
    return y[order], y, raw, dict(identity=identity, id_dtype=str(raw.dtype), value_dtype=str(y.dtype),
                                 order_sha256=array_hash(order), aligned_sha256=array_hash(y[order]),
                                 file_bytes={k: (LOO/k).stat().st_size for k in SHA})


def official(score, values, ids):
    import torch
    from dattri.metric.metrics import loo_corr
    with warnings.catch_warnings(record=True) as log:
        warnings.simplefilter("always")
        r, _ = loo_corr(torch.from_numpy(score), (torch.from_numpy(values), torch.from_numpy(ids)))
    return r.numpy(), sorted({entry.category.__name__ for entry in log})


def summary(metric, v):
    good = v[np.isfinite(v)]
    return dict(metric=metric, total=len(v), **describe(good), positive=int((good > 0).sum()),
                negative=int((good < 0).sum()), zero=int((good == 0).sum()))


def main(dest):
    start = perf_counter()
    d, lock = inputs()
    check(lock == read(LOCK), "冻结记录")
    rows, closure = closeout()
    check(closure == read(CLOSE/"check.json"), "008 分解")
    score, lab = d["score"], d["train_label"]
    y, original, ids, info = aligned(d["target_id"])
    r, notices = official(score, y, np.sort(ids))
    exact = pearson(score, y)
    same = np.isfinite(r) & np.isfinite(exact)
    common = same & np.isfinite(d["rho"])
    info.update(score=diagnostics(score), readout=diagnostics(y), author_dtype=str(r.dtype),
                mask_difference=int((np.isfinite(r) != np.isfinite(exact)).sum()),
                max_error=float(abs(r[same]-exact[same]).max()) if same.any() else None,
                notices=notices, common_LDS_LOO=int(common.sum()))
    stats = [summary("LOO_author", r), summary("LOO_float64", exact), summary("LDS", d["rho"]),
             summary("LOO_author_shared_LDS", r[common]), summary("LDS_shared_LOO", d["rho"][common])]
    if not info["identity"]:
        stats.append(summary("unaligned_diagnostic", official(score, original, ids)[0]))
    use, cols = valid(y), valid(score)
    both = cols & use
    results, details, local = [], {}, dict(author=r, independent=exact, lds=d["rho"])
    def add(name, x, h=1):
        row, detail, (obs, ref) = measure(name, x, lab, h)
        key = f"{name}_{h}"
        results.append(row)
        details[key] = detail
        local[key+"_obs"] = obs
        local[key+"_ref"] = ref
    if use.any():
        rank = standard(y[:, use])
        for h in LAGS:
            add("loo_rank", rank, h)
        add("loo_value", standard(y[:, use], rank=False))
    add("pixels", d["pixels"].astype(float)/255)
    if cols.any():
        add("score_rank", standard(score[:, cols]))
    if both.any():
        add("loo_shared", standard(y[:, both]))
        add("score_shared", standard(score[:, both]))
    decision = decide(results, info["readout"]["nonfinite"] or info["score"]["nonfinite"])
    print("作者复算", stats[:2], info["notices"], info["max_error"], info["mask_difference"])
    for row in results:
        print(row["source"], row["h"], row["A"])
    public = dest/"public"
    public.mkdir(parents=True, exist_ok=False)
    np.savez(dest/"local.npz", **local)
    for name, data in (("closeout008", rows), ("summary", stats), ("distance", results)):
        write_rows(public/(name+".csv"), data)
    check(digest(public/"closeout008.csv") == digest(CLOSE/"closeout008.csv"), "收尾表")
    write(public/"checks.json", dict(frozen=lock, lock_sha256=digest(LOCK), closeout=closure,
                                     loo=info, distance=details, decision=decision,
                                     csv_sha256={p.name: digest(p) for p in public.glob("*.csv")}))
    print(decision, perf_counter()-start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
