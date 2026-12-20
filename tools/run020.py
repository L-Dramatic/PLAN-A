"""先持久化预测，回读验证后再锁定无参考主判定。"""
from concurrent.futures import ThreadPoolExecutor
import json
import time

import numpy as np

from components020 import components
from freeze020 import (KEYS, LOCK, OUT, PATHS, SOURCE, TRAK, WORKERS, digest,
                       frozen, require, save, seal)
from metrics020 import primary
from run018 import checkpoint

STAGES = ("S5", "S20", "T5", "T20")
FIELDS = ("N K U rho theta F lambda t beta_m beta_100 C A H G L D amp_mean covariance clip_loss "
          "floor clip fallback invalid_q zero_g zero_v den_tiny den_nonpos z_nan z_inf valid reason").split()


def load(lock):
    from _harness import bank_stamp
    from corrected_lds import load_pool, load_pool_tda, predictions_tda
    pool = load_pool(PATHS["pool.npz"])
    require(bank_stamp(pool)==lock["bank"] and pool.seed_mode=="nested"
            and pool.margins.shape==(40,300,2000) and pool.margins.dtype==np.float64
            and np.isfinite(pool.margins).all(), "pool")
    gs = {}
    for method, name in (("S", SOURCE), ("T", TRAK)):
        tda = load_pool_tda(PATHS[name])
        g = predictions_tda(pool, tda, [0])
        meta = dict(method=tda.method, inner=tda.inner, features=tda.e_features,
                    units=tda.R_tda, member=0, subset_sha16=tda.subsets_sha16, shape=list(g.shape))
        require(meta==lock["inputs"][method] and g.shape==(300,2000) and g.dtype==np.float64
                and np.isfinite(g).all() and np.array_equal(g, tda.g[0]), "unit")
        gs[method] = g.copy()
        gs[method].setflags(write=False)
        del tda, g
    pool.margins.setflags(write=False)
    return pool, gs


def select(row, r, margins, g):
    ref, m, i, j = row[2:22], row[22:222], row[222:227], row[227:]
    require(r in (5,20) and len(row)==247 and np.all(np.diff(m)>0)
            and set(i)<set(j) and not set(ref)&set(j) and set(ref)|set(j)==set(range(40)), "slice")
    seeds = i if r==5 else j
    y = margins[np.ix_(seeds,m)]
    x = g[m]
    require(np.array_equal(x, np.take(g, m, axis=0)), "prediction order")
    for pos, seed in enumerate(seeds):
        require(np.array_equal(y[pos], np.take(margins[seed], m, axis=0)), "slice order")
    return x, y


def collect(plans, binding):
    rows, errors, shared = [], {}, {}
    for stage in STAGES:
        method, r = stage[0], int(stage[1:])
        errors[stage] = {}
        for s, b in KEYS:
            item = checkpoint(OUT/"scalars", binding, plans[s][b], stage)
            val = item["values"]
            require(set(val)==set(FIELDS), "schema")
            noise = [val[k] for k in ("lambda", "t", "beta_m", "beta_100", "amp_mean", "floor",
                                      "zero_v", "den_tiny", "den_nonpos", "z_nan", "z_inf")]
            if method=="S":
                shared[r,s,b] = noise
            else:
                require(shared[r,s,b]==noise, "shared Y")
            for k, e in item["audit"].items():
                errors[stage][k] = max(errors[stage].get(k, 0.), e)
            rows.append(dict(method=method, m=200, r=r, stream=s, b=b, **{k:val[k] for k in FIELDS}))
    require(len(rows)==len(list((OUT/"scalars").glob("*.json")))==1600, "budget")
    return rows, dict(binding=binding, count=len(rows), rows_sha256=seal(rows), max_abs=errors)


def confirm(name, obj, create=False):
    path = OUT/(name+".json")
    if create and not path.exists():
        save(path, obj)
    require(json.loads(path.read_bytes())==obj, name)


def finish(plans, create=False):
    rows, receipt = collect(plans, digest(LOCK))
    confirm("predictions", receipt, create)
    result, stats, leaves = primary(rows)
    gate = dict(**result, receipt_sha256=seal(receipt), summary_sha256=seal(stats), leave_sha256=seal(leaves))
    confirm("decision", gate, create)
    return rows, receipt, gate, stats, leaves


def run():
    lock, plans = frozen()
    import _heldout
    import _rmse_corrected as base
    root = OUT/"scalars"
    root.mkdir(exist_ok=True)
    binding = digest(LOCK)
    pool, gs = load(lock)
    print("inputs verified", flush=True)

    def job(params):
        stage, s, b = params
        row = plans[s][b]
        def compute():
            g, y = select(row, int(stage[1:]), pool.margins, gs[stage[0]])
            return components(base, g, y, deep=b in (0,199))
        checkpoint(root, binding, row, stage, compute)

    path = OUT/"times.json"
    times = json.loads(path.read_bytes()) if path.exists() else {}
    with _heldout.seed_noise(pool), ThreadPoolExecutor(max_workers=WORKERS) as workers:
        require(base.CLIP==2 and base.seed_noise_variance_stacked.__name__=="seed_noise_variance_stacked",
                "noise")
        for stage in STAGES:
            start, cpu = time.perf_counter(), time.process_time()
            missing = [(stage,s,b) for s,b in KEYS if not (root/f"{stage}_{s}_{b}.json").exists()]
            if not missing:
                continue
            for j, _ in enumerate(workers.map(job, missing), 1):
                if j%50==0:
                    print(stage, j, flush=True)
            times.setdefault(stage, []).append(dict(count=len(missing), seconds=time.perf_counter()-start,
                                                     cpu_seconds=time.process_time()-cpu))
            save(path, times)
    _, _, gate, _, _ = finish(plans, True)
    print(gate)


if __name__=="__main__":
    run()
