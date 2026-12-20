"""018 纯 CPU。预测阶段仅读普通分数，整批落盘复核后才允许评分。"""
from concurrent.futures import ThreadPoolExecutor
import json
import math
import time

import numpy as np

from audit018 import corrected_once, scale_check, slices
from freeze018 import (BANK, KEYS, LOCK, MAP, ORIGINAL, OUT, SOURCE, WORKERS, digest,
                       expanded, frozen, parts, prior_table, require, sha)
from run015 import save, seal

STAGES = ("W500", "D5000", "D4500")


def small_scale(y):
    require(y.shape == (5, 100, 2000) and y.dtype == np.float64 and np.isfinite(y).all(), "Y")
    h = y.var(axis=0, ddof=1).mean(axis=0)
    v = y.mean(axis=0).var(axis=0, ddof=1)
    d = v-h/5
    tiny = np.abs(d) < 1e-12
    with np.errstate(divide="ignore", invalid="ignore"):
        z = h/np.where(tiny, np.nan, d)
    lam = np.nan if np.isnan(z).all() else np.nanmedian(z)
    u = np.sqrt(1+lam/5) if np.isfinite(lam) and 1+lam/5 >= 0 else np.nan
    counts = [int(t.sum()) for t in (tiny, d <= 0, np.isnan(z), np.isinf(z))]
    return lam, u, counts


def product(u, n):
    if u is None or n is None:
        return None
    value = float(u)*float(n)
    return value if math.isfinite(value) else None


def predict(y, ordinary):
    lam, u, counts = small_scale(y)
    result = dict(lambda5=float(lam) if np.isfinite(lam) else None,
                  u=float(u) if np.isfinite(u) else None,
                  den_tiny=counts[0], den_nonpos=counts[1], z_nan=counts[2], z_inf=counts[3])
    for name, n in ordinary.items():
        result["W500_"+name] = product(u, n)
    result["audit"] = scale_check(y, lam, u, counts)
    if not np.isfinite(lam):
        result["scale_reason"] = "nonfinite_lambda"
    elif not np.isfinite(u):
        result["scale_reason"] = "invalid_sqrt"
    else:
        result["scale_reason"] = ""
    return result


def load(lock):
    from corrected_lds import load_pool, load_pool_tda, predictions_tda
    from _harness import bank_stamp

    pool = load_pool(BANK / "pool.npz")
    tda = load_pool_tda(ORIGINAL / SOURCE)
    g = predictions_tda(pool, tda, [0])
    require(bank_stamp(pool) == lock["bank"] and pool.seed_mode == "nested", "pool")
    require(pool.margins.shape == (40, 300, 2000) and g.shape == (300, 2000) and
            g.dtype == pool.margins.dtype == np.float64 and np.isfinite(g).all() and
            np.isfinite(pool.margins).all() and np.array_equal(g, tda.g[0]), "arrays")
    require((tda.method, tda.inner, tda.e_features, tda.R_tda, tda.subsets_sha16) ==
            ("source_L3", "single-trajectory", 1, 30, "5a80022843ba3099"), "SOURCE")
    info = dict(method=tda.method, inner=tda.inner, features=tda.e_features, member=0,
                units=tda.R_tda, subset_sha16=tda.subsets_sha16, shape=g.shape,
                margins=pool.margins.shape, finite=True, order_match=True)
    save(OUT / "banks.json", info)
    pool.margins.setflags(write=False)
    g.setflags(write=False)
    return pool, g


def ordinary_only():
    scores = {k: {} for k in KEYS}
    for name, (tag, n, _, _) in MAP.items():
        records = prior_table(tag, [n])
        for key in KEYS:
            scores[key][name] = float(records[key][n]) if records[key][n] else None
    return scores


def checkpoint(root, binding, row, stage, compute=None):
    s, b = map(int, row[:2])
    name = f"{stage}_{s}_{b}"
    path = root / (name+".json")
    link = [binding, name, sha(row)]
    if path.exists():
        data = json.loads(path.read_bytes())
        require(data.pop("sha256") == seal(data) and data["binding"] == link, "checkpoint "+name)
    else:
        require(compute is not None, "missing "+name)
        start = time.perf_counter()
        value = compute()
        data = dict(binding=link, value=value, seconds=time.perf_counter()-start)
        save(path, dict(data, sha256=seal(data)))
    return data["value"]


def collect(root, plans, binding):
    ordinary = ordinary_only()
    rows, audit = [], {stage: [] for stage in STAGES}
    for s, b in KEYS:
        row = plans[s][b]
        require(tuple(row[:2]) == (s, b), "key")
        values = dict(stream=s, b=b)
        for stage in STAGES:
            record = checkpoint(root, binding, row, stage)
            check = record.pop("audit")
            if check is not None:
                require(check <= 1e-10, "audit")
                audit[stage].append(check)
            values.update(record)
        reasons = [values.pop("scale_reason")]
        for name, n in ordinary[s, b].items():
            key = "W500_"+name
            require(product(values["u"], n) == values[key], "product")
        for key in ("W500_S", "W500_E", "W500_T", "D5000", "D4500"):
            valid = values[key] is not None
            values[key+"_valid"] = int(valid)
            if not valid:
                reasons.append(key+"_nonfinite")
        values["reason"] = ",".join(filter(None, reasons))
        values["valid"] = int(not values["reason"])
        rows.append(values)
    return rows, {k: dict(n=len(v), max_residual=max(v, default=None)) for k, v in audit.items()}


def run():
    lock, plans = frozen()
    import _heldout
    import _rmse_corrected as base

    pool, g = load(lock)
    root = OUT / "scalars"
    root.mkdir(exist_ok=True)
    binding = digest(LOCK)
    ordinary = ordinary_only()
    timer = OUT / "times.json"
    times = json.loads(timer.read_bytes()) if timer.exists() else {}

    def work(job):
        stage, s, b = job
        row = plans[s][b]
        def compute():
            _, m, i, cal, _ = parts(row)
            if stage == "W500":
                y = pool.margins[np.ix_(i, m)]
                slices(row, stage, pool.margins, y)
                return predict(y, ordinary[s, b])
            if stage == "D5000":
                a, cols = expanded(row)
                x, y = g[cols], pool.margins[np.ix_(a, cols)]
            else:
                x, y = g, pool.margins[cal]
            slices(row, stage, pool.margins, y, g, x)
            value, residual = corrected_once(base._estimate, x, y, deep=b in (0, 199))
            return {stage: value, "audit": residual}
        checkpoint(root, binding, row, stage, compute)

    with _heldout.seed_noise(pool), ThreadPoolExecutor(max_workers=WORKERS) as workers:
        require(base.CLIP == 2 and base.seed_noise_variance_stacked.__name__ ==
                "seed_noise_variance_stacked", "estimator")
        for stage in STAGES:
            if stage in times:
                continue
            start, cpu = time.perf_counter(), time.process_time()
            for i, _ in enumerate(workers.map(work, [(stage, s, b) for s, b in KEYS]), 1):
                if i % 20 == 0:
                    print(stage, i, flush=True)
            times[stage] = dict(seconds=time.perf_counter()-start, cpu_seconds=time.process_time()-cpu)
            save(timer, times)
            print(stage, times[stage])
    rows, audit = collect(root, plans, binding)
    require(len(list(root.glob("*.json"))) == 1200, "budget")
    receipt = dict(lock=binding, rows_sha256=seal(rows), audit=audit, count=len(rows))
    save(OUT / "verified.json", receipt)
    print(receipt)


if __name__ == "__main__":
    run()
