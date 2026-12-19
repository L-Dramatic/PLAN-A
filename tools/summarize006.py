"""第 006 轮 CPU 汇总。验证冻结输入，再从核及逐次前向 Q 重建所有对照。"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from basis004 import SEEDS
from capture002 import array_hash
from capture006 import score
from capture_dattri import check, digest
from forward006 import aggregate
from freeze006 import LOCK, ORDER, verify
from metrics006 import ORIGINAL, analyze
from replay003 import evaluate
from replay006 import ROOT, replay
from summarize_001 import read
from swap import write_rows


def load_forward(folder, records, data, spec):
    rec = read(folder / "run.json")
    raw = folder / "cache.npz"
    hashes = folder / "hashes.json"
    check(digest(raw) == rec["cache_sha256"] and digest(hashes) == rec["hashes_sha256"]
          and digest(LOCK) == rec["lock_sha256"] and rec["rng_restored"] and not rec["tf32"]
          and rec["script_sha256"] == digest("tools/forward006.py")
          and rec["kernels"] == {n: records[n]["k_sha256"] for n in ORDER}, "前向记录或核变化")
    with np.load(raw, allow_pickle=False) as z:
        check(np.array_equal(z["train_id"], data["train_id"]), "前向次序变化")
        for g in "AB":
            check(array_hash(z[g]) == rec["eval_sha256"][g] == spec["inputs"][g+"101"]["q_sha256"],
                  "无掩码回放有变")
        draws = z["draws"]
    check(draws.shape == (2, 20, 10, 5000) and array_hash(draws) == rec["raw_sha256"], "Q 形状或哈希")
    outputs = [array_hash(x) for x in draws.reshape(-1, 5000)]
    check(read(hashes) == outputs and len(set(outputs)) == rec["unique"] == 400, "逐次输出有变")
    weights = aggregate(draws)
    check({f"{g}_{r}_{d}": array_hash(x) for (r, d), z in weights.items() for g, x in z.items()}
          == rec["averaged_sha256"], "平均 Q 次序")
    return weights, dict(rec, run_sha256=digest(folder / "run.json"))


def main(out, captures, forward):
    start = perf_counter()
    spec = verify()
    base, data, kernels, orig_q, freq, swaps, info, local = replay(captures)
    weights, log = load_forward(forward, info["kernels"], data, spec)
    print("全部输入、四格回放、前向及核哈希已核对", flush=True)
    arms = {ORIGINAL: base}
    for key, groups in weights.items():
        arm = arms[key] = {"A": {}, "B": {}}
        for g in "AB":
            for s in SEEDS:
                x = evaluate(score(kernels[g][s], groups[g]), data)
                arm[g][s] = {k: x[k] for k in ("valid", "lists", "ok", "rho", "ties")}
                arm[g][s].update(seed=s, group=g, target_id=data["target_id"])
    rows, audit, arrays = analyze(arms, data, orig_q, weights)
    if audit["decision"]["status"] != "pending":
        check(rows[0]["large_count"] == info["history"]["frequency"]["ge3"]
              and rows[0]["large_targets"] == info["history"]["frequency"]["affected"]
              and rows[0]["T"] == swaps[0]["T"], "跨表原始基线不符")
        for key in ("within_A", "within_B", "cross_different", "first_both"):
            check(abs(rows[0][key] - info["history"]["cross"][key]) < 1.e-12, "跨组基线")
    check(all(array_hash(kernels[n[0]][int(n[1:])]) == log["kernels"][n] for n in ORDER),
          "打分修改了缓存的核")
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / "swap.npz", target_id=data["target_id"], **local)
    np.savez_compressed(out / "metrics.npz", **arrays)
    public = out / "public"
    public.mkdir()
    for name, entries in (("summary", rows), ("frequency", freq), ("swap", swaps)):
        write_rows(public / (name + ".csv"), entries)
    checks = dict(info, frozen=spec, forward=log, metrics=audit,
                  csv_sha256={p.name: digest(p) for p in public.glob("*.csv")},
                  script_sha256={p.name: digest(p) for p in Path("tools").glob("*006.py")})
    (public / "checks.json").write_bytes(
        (json.dumps(checks, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode())
    print("换图敏感项", info["swap"]["decision"], "干预", audit["decision"]["status"],
          "耗时", perf_counter()-start, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--captures", type=Path, default=ROOT)
    parser.add_argument("--forward", type=Path, default=Path("runs/forward006"))
    args = parser.parse_args()
    main(args.out, args.captures, args.forward)
