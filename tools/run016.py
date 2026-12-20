"""016 单配置配对驱动。断点仅含标量、输入摘要及计时。"""
import argparse
import hashlib
import json
import time

import numpy as np

from freeze016 import BANK, K, LOCK, OUT, PIN, TOL, TRAK, digest, frozen, require, verify
from run015 import save, seal


def bridge(u, f):
    h = 2*np.sin(np.pi*np.clip(u, -1., 1.)/6)
    return float(6*np.arcsin(np.clip(f*h, -1., 1.)/2)/np.pi)


def factor(theta, rho):
    return (theta/rho, 0) if abs(rho) > 1e-12 else (1., 1)


def noise(v, h, p, author):
    raw = v-h
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.sqrt(v/np.maximum(raw, v/4))
        ap = a*p
    bounded = np.clip(ap, -1., 1.)
    bad = int((~np.isfinite(ap)).sum())
    row = dict(floor=int(sum(raw < v/4)), invalid_q=bad, zero_v=int(sum(v == 0)),
               mean_a=float(a.mean()), clip=None, cov=None, mean_l=None, query_diff=None,
               theta_diff=None)
    if not bad:
        cov = float(np.mean((a-a.mean())*(p-p.mean())))
        loss = float((bounded-ap).mean())
        row.update(clip=int(sum(abs(ap) > 1)), cov=cov, mean_l=loss,
                   query_diff=float(max(abs(bounded-author))),
                   theta_diff=float(abs(author.mean()-(a.mean()*p.mean()+cov+loss))))
    return row


def details(g, ma, shared, old):
    import _rmse_corrected as base

    y, v, h = shared
    sp, tau = base._spearman_kendall(g, y)
    n, tk = float(sp.mean()), float(tau.mean())
    u = float(((101*sp-3*tau)/98).mean())
    p = base._colwise_corr(g, y)
    q, diag = base.corrected_pearson(g, y, h, clip=2.)
    rho, theta = float(p.mean()), float(q.mean())
    f, fallback = factor(theta, rho)
    c = bridge(u, f)
    trial = noise(v, h, p, q)
    require(trial["floor"] == int(diag["floored"].sum()), "floor")
    if old is None:
        ref_n, ref_c = [base._estimate(k, g, ma) for k in ("naive", "corrected")]
    else:
        ref_n, ref_c = float(old["naive"]), float(old["corrected"])
    trial.update(N=n, Tauk=tk, U=u, rho=rho, theta=theta, F=f, C=c, fallback=fallback,
                 zero_g=int(sum(np.var(g, axis=0) == 0)), check_N=ref_n, check_C=ref_c,
                 diff_N=abs(n-ref_n), diff_C=abs(c-ref_c))
    return trial


def paired(plan, old, ref, pool, gs):
    masks, seeds = plan[21:121], plan[121:]
    require(not set(plan[1:21]).intersection(seeds), "seed overlap")
    ma = pool.margins[np.ix_(seeds, masks)]
    y = ma.mean(axis=0)
    shared = y, y.var(axis=0, ddof=1), ma.var(axis=0, ddof=1).mean(axis=0)/5
    require(ma.shape == (5, 100, 2000) and ma.dtype == np.float64, "margins")
    ma.setflags(write=False)
    e, t = [details(g[masks], ma, shared, prev) for g, prev in zip(gs, (old, None), strict=True)]
    require(e["floor"] == t["floor"] and np.allclose(e["mean_a"], t["mean_a"],
            atol=0, rtol=0, equal_nan=True), "shared noise")
    row = dict(stream=int(old["stream"]), b=int(old["b"]), R_T=ref,
               P=K*t["N"], S=bridge(t["U"], e["F"]), paired=1)
    for key, data in (("E", e), ("T", t)):
        row.update({key+"_"+k: val for k, val in data.items()})
    bad = [k for k, v in row.items() if v is None or not np.isfinite(v)]
    mismatch = [k for k, v in row.items() if ("diff" in k and k not in bad and v > TOL)]
    row.update(valid=int(not bad and not mismatch),
               reason=",".join(bad + ["mismatch_"+k for k in mismatch]))
    return {k: v if v is None or isinstance(v, str) or np.isfinite(v) else None
            for k, v in row.items()}


def checkpoint(name, lock_hash, plan, compute):
    path = OUT / "scalars" / (name + ".json")
    binding = [lock_hash, name, hashlib.sha256(plan.tobytes()).hexdigest()]
    if path.exists():
        data = json.loads(path.read_bytes())
        require(data.pop("sha256") == seal(data) and data["binding"] == binding, "checkpoint")
    else:
        start, cpu = time.perf_counter(), time.process_time()
        value = compute()
        data = dict(binding=binding, value=value, seconds=time.perf_counter()-start,
                    cpu_seconds=time.process_time()-cpu)
        save(path, dict(data, sha256=seal(data)))
    return data


def load(lock):
    from corrected_lds import load_pool, load_pool_tda, predictions_tda
    from _harness import bank_stamp

    verify(OUT / TRAK, PIN)
    pool = load_pool(BANK / "pool.npz")
    require(bank_stamp(pool) == lock["bank"] and pool.seed_mode == "nested"
            and pool.margins.shape == (40, 300, 2000) and np.isfinite(pool.margins).all(), "pool")
    meta = dict(margins=pool.margins.shape, seed_mode=pool.seed_mode, order_match=True)
    predictions = []
    for key, path, method, count in (("E", BANK / "pool_tda_ekfac.npz", "ekfac", 1),
                                      ("T", OUT / TRAK, "trak10", 10)):
        tda = load_pool_tda(path)
        g = predictions_tda(pool, tda, [0])
        meta[key] = dict(method=tda.method, inner=tda.inner, features=tda.e_features,
                         units=tda.R_tda, member=0, subset_sha16=tda.subsets_sha16, shape=g.shape)
        print(key, meta[key])
        require(tda.method == method and tda.e_features == count and
                g.shape == (300, 2000) and np.isfinite(g).all() and
                g.dtype == np.float64 and np.array_equal(g, tda.g[0]), "unit")
        predictions.append(g)
        del tda
    save(OUT / "banks.json", meta)
    return pool, predictions


def run(fetch):
    rows, plans, lock = frozen()
    from corrected_lds.banks.hub import download
    import _heldout
    import _rmse_corrected as base

    if fetch:
        download(lock["data"]+"/cifar10/"+TRAK, OUT / TRAK, PIN)
    pool, gs = load(lock)
    binding = digest(LOCK)
    (OUT / "scalars").mkdir(exist_ok=True)
    with _heldout.seed_noise(pool):
        require(base.seed_noise_variance_stacked.__name__ == "seed_noise_variance_stacked", "noise")
        for b in range(200):
            ref = plans[0][b, 1:21]

            def estimate():
                v = base._estimate("corrected", gs[1], pool.margins[ref])
                return v if np.isfinite(v) else None

            r = checkpoint(f"ref_{b}", binding, ref, estimate)["value"]
            for s in (0, 1):
                plan = plans[s][b]
                result = checkpoint(f"{s}_{b}", binding, plan,
                    lambda: paired(plan, rows[200*s+b], r, pool, gs))["value"]
                require("mismatch" not in result["reason"], "numerical disagreement")
            if (b+1) % 10 == 0:
                print("completed", b+1, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    run(parser.parse_args().download)
