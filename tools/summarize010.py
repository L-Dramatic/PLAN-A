"""离线分解和仅从 64 份 logits 重建的配对汇总。无训练入口。"""
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np

from capture002 import array_hash
from capture_dattri import check, digest
from freeze007 import write
from freeze010 import LOCK, configure, verified
from metrics010 import analyze, decompose, gate, readouts, stats
from summarize_001 import read
from swap import write_rows
from train010 import PROJ, RUN, checked, verify_repeat


def projection(previous):
    d, y, rho = previous
    rows, info, values = [], dict(lock=digest(LOCK)), {}
    for name, labels in (("raw", None), ("label", d["train_label"])):
        v, ok, summary = decompose(d["score"], y, 250, labels)
        if labels is None:
            check(np.array_equal(np.isfinite(rho), ok), "009 掩码")
            np.testing.assert_allclose(v["r"], rho[ok], atol=1e-13, rtol=0)
            summary["max_vs009"] = float(abs(v["r"]-rho[ok]).max())
        info[name] = summary
        for key, a in v.items():
            rows.append(dict(control=name, metric=key, **stats(a)))
            values[name+"_"+key] = a
    return rows, info, values


def main(dest):
    start = perf_counter()
    configure()
    orders, tensors, previous = verified()
    p_rows, proj, arrays = projection(previous)
    if dest is None:
        PROJ.mkdir(exist_ok=False)
        np.savez(PROJ/"values.npz", **arrays)
        write_rows(PROJ/"projection.csv", p_rows)
        write(PROJ/"record.json", proj)
        print(proj, perf_counter()-start)
        return
    check(proj == read(PROJ/"record.json"), "分解复算")
    label = tensors[-1].numpy()
    logs, values = [], []
    for i, order in enumerate(orders):
        rec, logits = checked(RUN/f"{i:02}", i, order, label)
        logs.append(rec)
        values.append(readouts(logits, label)[:2])
    for r in range(4):
        verify_repeat(logs[16*r:16*(r+1)])
    check(len(logs) == 64 and len({v["init"] for v in logs}) == 4, "缺项或跨重复初始化相同")
    summaries, results = [], {}
    for i, name in enumerate(("log_odds", "CE")):
        rows, info, details = analyze(np.stack(values)[:, i].reshape(4, 2, 4, 2, 299), name)
        summaries.extend(rows)
        results[name] = info
        arrays[name] = details
    main_values = results["log_odds"]
    decision = gate(main_values["U_C"], main_values["U_F"])
    public = dest/"public"
    public.mkdir(parents=True, exist_ok=False)
    np.savez(dest/"detail.npz", **arrays)
    write_rows(public/"projection.csv", p_rows)
    write_rows(public/"summary.csv", summaries)
    check(digest(public/"projection.csv") == digest(PROJ/"projection.csv"), "旧分解表")
    lock = read(LOCK)
    sequences = lock.pop("orders_sha256")
    lock["ordered_hashes_digest"] = array_hash(np.array(sequences, dtype="S64"))
    audit = dict(completed=len(logs), unique_initializations=4, matching_traces_per_repeat=True,
                 verified_sizes=3950*len(logs), max_ce_error=max(v["error"] for v in logs),
                 logits_digest=array_hash(np.array([v["logits"] for v in logs], dtype="S64")))
    write(public/"checks.json", dict(frozen=lock, projection=proj, training=audit, results=results,
                                     decision=decision, csv_sha256={p.name: digest(p) for p in public.glob("*.csv")}))
    print(decision, audit, perf_counter()-start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    main(parser.parse_args().out)
