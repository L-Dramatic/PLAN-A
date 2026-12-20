"""017 三个独立阶段，按角色限制计算输入。每次作者调用后保存绑定断点。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import time

import numpy as np

from freeze017 import (BANK, LOCK, OUT, PIN, SOURCE, WORKERS, digest, frozen, parts,
                       require, sha, verify)
from metrics017 import CELLS, noise, number
from run015 import save, seal


def load(lock):
    from _harness import bank_stamp
    from corrected_lds import load_pool, load_pool_tda, predictions_tda

    verify(OUT / SOURCE, PIN)
    pool = load_pool(BANK / "pool.npz")
    require(bank_stamp(pool) == lock["bank"] and pool.seed_mode == "nested" and
            pool.margins.shape == (40, 300, 2000) and pool.margins.dtype == np.float64
            and np.isfinite(pool.margins).all(), "pool")
    info = dict(order_match=True, finite=True, shape=pool.margins.shape, seed_mode=pool.seed_mode)
    predictions = {}
    for key, path, method, inner in (
            ("E", BANK / "pool_tda_ekfac.npz", "ekfac", "single-member"),
            ("S", OUT / SOURCE, "source_L3", "single-trajectory")):
        tda = load_pool_tda(path)
        info[key] = dict(method=tda.method, inner=tda.inner, features=tda.e_features, units=tda.R_tda,
                         member=0, subset_sha16=tda.subsets_sha16, shape=[tda.M, tda.Q])
        print(key, info[key])
        require((tda.method, tda.inner, tda.e_features, tda.R_tda) == (method, inner, 1, 30), "unit")
        g = predictions_tda(pool, tda, [0])
        require(g.shape == (300, 2000) and g.dtype == np.float64 and np.isfinite(g).all()
                and np.array_equal(g, tda.g[0]), "predictions")
        g.setflags(write=False)
        predictions[key] = g
        del tda
    pool.margins.setflags(write=False)
    save(OUT / "banks.json", info)
    return pool, predictions


def scalar(root, binding, name, fn=None):
    path = root / (name+".json")
    if path.exists():
        record = json.loads(path.read_bytes())
        require(record.pop("sha256") == seal(record) and record["binding"] == binding
                and record["name"] == name, "checkpoint "+name)
    else:
        require(fn is not None, "missing "+name)
        value = fn()
        record = dict(name=name, binding=binding, value=value)
        save(path, dict(record, sha256=seal(record)))
    return record["value"]


def grid(order):
    return [(i, masks) for i in range(3) for masks in order.reshape(3, 100)]


def calibration(g, margins, cal, order, estimate, put):
    ma = margins[cal]
    put("L", lambda: number(estimate("corrected", g, ma)))
    def variance():
        h = ma.var(axis=0, ddof=1).mean(axis=0)
        v = ma.mean(axis=0).var(axis=0, ddof=1)
        return noise(h, v)
    put("noise", variance)
    for key, (i, masks) in zip(CELLS, grid(order), strict=True):
        put(key, lambda: number(estimate("naive", g[masks], ma[5*i:5*i+5][:, masks])))


def estimation(g, margins, est, masks, estimate, put):
    x, y = g[masks], margins[np.ix_(est, masks)]
    put("N_S", lambda: number(estimate("naive", x, y)))
    put("C_S", lambda: number(estimate("corrected", x, y)))


def run(fetch):
    lock, plans = frozen()
    from corrected_lds.banks.hub import download
    import _heldout
    import _rmse_corrected as base

    if fetch:
        download(lock["data"]+"/cifar10/"+SOURCE, OUT / SOURCE, PIN)
    pool, g = load(lock)
    root = OUT / "scalars"
    root.mkdir(exist_ok=True)
    binding = digest(LOCK)
    timer = OUT / "times.json"
    times = json.loads(timer.read_bytes()) if timer.exists() else {}
    def work(job):
        stage, row = job
        ref, masks, est, cal, order = parts(row)
        s, b = row[:2]
        if stage == "reference":
            scalar(root, [binding, sha(ref)], f"ref_{b}",
                   lambda: number(base._estimate("corrected", g["S"], pool.margins[ref])))
            return
        def put(name, fn):
            scalar(root, [binding, sha(row)], f"{s}_{b}_{name}", fn)
        if stage == "calibration":
            calibration(g["E"], pool.margins, cal, order, base._estimate, put)
        elif stage == "estimation":
            estimation(g["S"], pool.margins, est, masks, base._estimate, put)
        else:
            raise ValueError(stage)

    with _heldout.seed_noise(pool), ThreadPoolExecutor(max_workers=WORKERS) as workers:
        require(base.CLIP == 2 and base.seed_noise_variance_stacked.__name__ ==
                "seed_noise_variance_stacked", "noise")
        for stage in ("calibration", "estimation", "reference"):
            if stage in times:
                continue
            rows = plans[0] if stage == "reference" else np.concatenate(plans)
            wall, cpu = time.perf_counter(), time.process_time()
            for i, _ in enumerate(workers.map(work, ((stage, row) for row in rows)), 1):
                if i % 20 == 0:
                    print(stage, i, flush=True)
            times[stage] = dict(seconds=time.perf_counter()-wall, cpu_seconds=time.process_time()-cpu,
                                rows=len(rows))
            save(timer, times)
            print(stage, times[stage])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    run(parser.parse_args().download)
