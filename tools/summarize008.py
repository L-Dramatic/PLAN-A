"""只从冻结缓存重建两份面板汇总。公开文件与逐目标、逐对、逐行结果分开。"""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from capture_dattri import check, digest
from freeze007 import write
from freeze008 import direct, load
from metrics008 import analyze, decide
from panel008 import verified
from summarize_001 import read
from swap import write_rows
from weights007 import describe


def cost(x):
    # 每个删除集合训练一次可同时评价全部端点。只计次数，不假定耗时。
    lists = np.sort(x["lists"][:, x["pairs"].ravel()], axis=-1)
    o, d = lists[:8], lists[8:]
    same = (d == o[np.arange(len(d)) % 8]).all(2)
    unique = len(np.unique(lists.reshape(-1, 10), axis=0))
    return dict(occurrences=int(lists.size//10), matched=int(same.sum()),
                matched_both_repeats=int((same[:8] & same[8:]).sum()),
                after_matched=int(lists.size//10-same.sum()), unique=unique,
                all_duplicates_saved=int(lists.size//10-unique))


def main(dest):
    start = perf_counter()
    x, lock = load()
    overlap, detail = direct(x["lists"])
    check(overlap[0] == lock["direct"] and all(np.array_equal(x[k], v) for k, v in detail.items()),
          "直接比较不符")
    distribution = {k: describe(a.mean(0)) for k, a in detail.items()}
    distribution.update(identical=describe((detail["changes"] == 0).mean(0)),
                        half_l1=describe(x["half_l1"]), zero_delta=int((x["half_l1"] == 0).sum()))
    results, summary, jack, raw = {}, [], [], {}
    for panel in ("old", "new"):
        if panel == "old":
            ix, y = x["indices"], x["truth"]
        else:
            ix, y, record = verified(x)
        rows, stats, result, arrays = analyze(panel, x, ix, y)
        if panel == "old":
            check(result == read(Path("runs/old008/old.json")), "旧面板先行结果变化")
        results[panel] = result
        summary.extend(rows)
        jack.extend(stats)
        raw.update({panel+"_"+k: v for k, v in arrays.items()})
    decision = decide(results["old"], results["new"])
    dest.mkdir(parents=True, exist_ok=False)
    np.savez(dest/"detail.npz", **raw)
    public = dest/"public"
    public.mkdir()
    for key, rows in (("overlap", overlap), ("summary", summary), ("jackknife", jack)):
        write_rows(public/(key+".csv"), rows)
    checks = dict(frozen=lock, panel=record, results=results, decision=decision,
                  target_distributions=distribution, deletion_counts=cost(x),
                  csv_sha256={p.name: digest(p) for p in public.glob("*.csv")},
                  script_sha256={p.name: digest(p) for p in Path("tools").glob("*008.py")})
    write(public/"checks.json", checks)
    print(decision, checks["deletion_counts"], perf_counter()-start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
