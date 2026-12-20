"""019 CPU 预测与核验。只在预测落盘后构建固定读出对照 P。"""
from concurrent.futures import ThreadPoolExecutor
import json
import time

import numpy as np

from components019 import NOISE, components, value, variants
from freeze019 import (KEYS, LOCK, OUT, PATHS, ROOT, SOURCE, TRAK, WORKERS, digest,
                       frozen, prior_table, require, split)
from run015 import save, seal
from run018 import checkpoint

STAGES = ("S5", "S20", "T5", "T20")
COMMON = ("N", "K", "U", "rho", "theta", "F", *NOISE, "floor", "clip", "fallback",
          "invalid_q", "zero_g", "zero_v", "C", "A", "V", "D", "W")
OLD_T = dict(N="N", K="Tauk", U="U", rho="rho", theta="theta", F="F", C="C",
             floor="floor", clip="clip", fallback="fallback", invalid_q="invalid_q",
             zero_g="zero_g", zero_v="zero_v")


def load(lock):
    from _harness import bank_stamp
    from corrected_lds import load_pool, load_pool_tda, predictions_tda
    pool = load_pool(PATHS["pool.npz"])
    require(bank_stamp(pool) == lock["bank"] and pool.seed_mode == "nested"
            and pool.margins.shape == (40, 300, 2000) and pool.margins.dtype == np.float64
            and np.isfinite(pool.margins).all(), "pool")
    info = dict(margins=pool.margins.shape, order_match=True, finite=True)
    gs = {}
    for method, name, tag in (("S", SOURCE, "017"), ("T", TRAK, "016")):
        tda = load_pool_tda(PATHS[name])
        g = predictions_tda(pool, tda, [0])
        meta = dict(method=tda.method, inner=tda.inner, features=tda.e_features,
                    units=tda.R_tda, member=0, subset_sha16=tda.subsets_sha16, shape=list(g.shape))
        expected = json.loads((ROOT/"reports"/tag/"checks.json").read_bytes())["banks"][method]
        require(meta == expected and g.shape == (300, 2000) and g.dtype == np.float64
                and np.isfinite(g).all() and np.array_equal(g, tda.g[0]), "unit")
        g.setflags(write=False)
        gs[method] = g
        info[method] = meta
        del tda
    pool.margins.setflags(write=False)
    save(OUT/"banks.json", info)
    return pool, gs


def old_tables():
    return (prior_table("017", ("N_S", "C_S")), prior_table("016", ["T_"+v for v in OLD_T.values()]),
            prior_table("018", ("lambda5", "u", "W500_S", "W500_T", *NOISE[2:])))


def reused(t, w):
    row = {k: float(t["T_"+v]) for k, v in OLD_T.items()}
    row.update({k: float(w["lambda5" if k == "lambda" else k]) for k in NOISE})
    for k in ("floor", "clip", "fallback", "invalid_q", "zero_g", "zero_v", *NOISE[2:]):
        row[k] = int(row[k])
    row.update(variants(row))
    return row


def verify_old(row, old, method, key):
    source, trak, noise = [table[key] for table in old]
    want = ({"N": source["N_S"], "C": source["C_S"]} if method == "S" else
            {k: trak["T_"+v] for k, v in OLD_T.items()})
    want.update({"u": noise["u"], "lambda": noise["lambda5"], "W": noise["W500_"+method]})
    want.update({k: noise[k] for k in NOISE[2:]})
    errors = {}
    for name, target in want.items():
        errors[name] = abs(row[name]-float(target))
        require(errors[name] <= 1e-12, "history "+method+" "+name)
    return errors


def select(row, r, margins, g):
    ref, m, i, j = split(row)
    seeds = i if r == 5 else j
    require(r in (5, 20) and not set(seeds) & set(ref), "reference leak")
    y = margins[np.ix_(seeds, m)]
    x = g[m]
    require(np.array_equal(x, np.take(g, m, axis=0)), "prediction order")
    for pos, seed in enumerate(seeds):
        require(np.array_equal(y[pos], np.take(margins[seed], m, axis=0)), "slice")
    return x, y


def read_batch(plans, binding, include_p=False):
    records = {}
    errors = {}
    old = old_tables()
    for stage in STAGES:
        method, r = stage[0], int(stage[1:])
        for s, b in KEYS:
            row = plans[s][b]
            data = checkpoint(OUT/"scalars", binding, row, stage)
            item = data["values"]
            require(set(item) == set(COMMON) | ({"Z"} if stage == "S5" else set()), "schema")
            audit = dict(data["audit"])
            if r == 5:
                audit.update({"old_"+k: v for k, v in verify_old(item, old, method, (s, b)).items()})
            if method == "T":
                for k in NOISE:
                    a, z = records[f"S{r}"][s, b][k], item[k]
                    require(a == z or (a is not None and z is not None and abs(a-z) <= 1e-12),
                            "shared noise")
            for k, v in audit.items():
                errors.setdefault(stage, {})[k] = max(v, errors.get(stage, {}).get(k, 0.))
            records.setdefault(stage, {})[s, b] = item
    ordered = [records[stage][key] for stage in STAGES for key in KEYS]
    receipt = dict(binding=binding, stage_order=list(STAGES), count=len(ordered),
                   rows_sha256=seal(ordered), max_abs=errors)
    if not include_p:
        return receipt
    require(json.loads((OUT/"predictions.json").read_bytes()) == receipt, "predictions")
    p = {key: checkpoint(OUT/"scalars", binding, plans[key[0]][key[1]], "P") for key in KEYS}
    return records, p, dict(receipt, P_sha256=seal([p[key] for key in KEYS]))


def run():
    lock, plans = frozen()
    import _heldout
    import _rmse_corrected as base
    pool, gs = load(lock)
    binding = digest(LOCK)
    old = old_tables()
    root = OUT/"scalars"
    root.mkdir(exist_ok=True)
    timing = OUT/"times.json"
    times = json.loads(timing.read_bytes()) if timing.exists() else {}

    def job(params):
        stage, s, b = params
        key = s, b
        row = plans[s][b]
        def compute():
            if stage == "P":
                _, _, i, _ = split(row)
                return value(base._estimate("naive", gs["S"], pool.margins[i]))
            if stage == "T5":
                return dict(values=reused(old[1][key], old[2][key]), audit={})
            shared = None
            if stage == "T20":
                shared = checkpoint(root, binding, row, "S20")["values"]
            g, y = select(row, int(stage[1:]), pool.margins, gs[stage[0]])
            vals, audit = components(base, g, y, shared, fixed=stage == "S5", deep=b in (0, 199))
            return dict(values=vals, audit=audit)
        result = checkpoint(root, binding, row, stage, compute)
        if stage in ("S5", "T5"):
            verify_old(result["values"], old, stage[0], key)

    with _heldout.seed_noise(pool), ThreadPoolExecutor(max_workers=WORKERS) as workers:
        require(base.CLIP == 2 and base.seed_noise_variance_stacked.__name__ ==
                "seed_noise_variance_stacked", "noise")
        for stage in (*STAGES, "P"):
            if stage == "P":
                receipt = read_batch(plans, binding)
                if (OUT/"predictions.json").exists():
                    require(json.loads((OUT/"predictions.json").read_bytes()) == receipt, "drift")
                else:
                    save(OUT/"predictions.json", receipt)
                require(json.loads((OUT/"predictions.json").read_bytes()) == receipt, "readback")
                print("predictions verified", receipt["count"], flush=True)
            if stage in times:
                continue
            wall, cpu = time.perf_counter(), time.process_time()
            for i, _ in enumerate(workers.map(job, [(stage, s, b) for s, b in KEYS]), 1):
                if i % 50 == 0:
                    print(stage, i, flush=True)
            times[stage] = dict(seconds=time.perf_counter()-wall, cpu_seconds=time.process_time()-cpu)
            save(timing, times)
    _, _, full = read_batch(plans, binding, True)
    require(len(list(root.glob("*.json"))) == 2000, "checkpoints")
    save(OUT/"verified.json", full)
    print("complete", times)


if __name__ == "__main__":
    run()
