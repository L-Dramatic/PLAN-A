"""CPU 单点复现。复用作者函数，分阶段保存经输入摘要绑定的标量断点。"""
import hashlib
import json
import platform
import sys

import numpy as np
import scipy

from inputs015 import BANK, B, FILES, KINDS, ROOT, digest, require, setup, verify

OUT = BANK.parent
METRICS = ("bias", "sd", "rmse")


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n",
                   encoding="utf8", newline="\n")
    tmp.replace(path)


def stats(values):
    x = np.asarray([v for v in values if v is not None], dtype=float)
    require(np.isfinite(x).all(), "nonfinite")
    n = len(x)
    return dict(n=n, bias=float(x.mean()) if n else None,
                sd=float(x.std(ddof=1)) if n > 1 else None,
                rmse=float(np.sqrt(np.mean(x**2))) if n else None)


def errors(estimates, refs):
    return [None if a is None or r is None else a-r for a, r in zip(estimates, refs, strict=True)]


def gate(refs, main, targets):
    ref = stats(refs)
    actual = {"reference": {"mean": ref["bias"], "sd": ref["sd"]}}
    counts = {"reference": ref["n"]}
    for k in KINDS:
        s = stats(errors(main[k], refs))
        counts[k] = s.pop("n")
        actual[k] = s
    diffs = {}
    for k, stat in actual.items():
        for m, value in stat.items():
            target = targets[k][m]
            diffs[k + "." + m] = dict(actual=value, target=target,
                                       abs_diff=None if value is None else abs(value-target))
    ok = all(n == B for n in counts.values()) and all(
        d["abs_diff"] is not None and d["abs_diff"] <= 1e-8 for d in diffs.values())
    return dict(passed=ok, tolerance=1e-8, counts=counts, comparisons=diffs)


def select(row, g, margins):
    masks, seeds = row[21:121], row[121:]
    return g[masks], margins[np.ix_(seeds, masks)]


def block(name, kind, plan, g, margins, estimate, binding):
    path = OUT / (name + ".json")
    values, fingerprints = [], []
    if path.exists():
        old = json.loads(path.read_bytes())
        checksum = old.pop("checksum")
        require(checksum == seal(old) and old["binding"] == binding and old["name"] == name,
                "checkpoint")
        values, fingerprints = old["values"], old["inputs"]
        require(len(values) == len(fingerprints) <= B, "checkpoint length")
    for b, row in enumerate(plan):
        fp = hashlib.sha256(row.tobytes()).hexdigest()
        if b < len(values):
            require(fp == fingerprints[b], "checkpoint row")
            continue
        x, y = ((g, margins[row[1:21]]) if name == "reference" else select(row, g, margins))
        v = estimate(kind, x, y)
        values.append(float(v) if np.isfinite(v) else None)
        fingerprints.append(fp)
        if (b+1) % 10 == 0:
            record = dict(name=name, binding=binding, values=values, inputs=fingerprints)
            save(path, dict(record, checksum=seal(record)))
            print(name, b+1, flush=True)
    return values, fingerprints


def seal(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def main():
    meta, plans = setup()
    from corrected_lds import load_pool, load_pool_tda, predictions_tda
    from _harness import bank_stamp
    import _heldout
    import _rmse_corrected as base

    for f, pin in FILES.items():
        verify(BANK / f, pin)
    pool = load_pool(BANK / "pool.npz")
    tda = load_pool_tda(BANK / "pool_tda_ekfac.npz")
    g = predictions_tda(pool, tda, [0])
    require(bank_stamp(pool) == meta["bank"], "fig2 stamp")
    require(pool.margins.shape == (40, 300, 2000) and g.shape == (300, 2000)
            and np.array_equal(g, tda.g[0]) and np.isfinite(g).all()
            and np.isfinite(pool.margins).all(), "bank dimensions or values")
    meta["verified_sha256"] = {f: digest(BANK / f) for f in FILES}
    meta["pairing"] = dict(margins=pool.margins.shape, predictions=g.shape, finite=True,
                           subset_order_sha16=tda.subsets_sha16, member_zero_equal=True,
                           tda_shape=tda.g.shape, train_query_and_subsets_match=True,
                           method=tda.method, seed_mode=pool.seed_mode)
    meta["environment"] = dict(python=platform.python_version(), numpy=np.__version__,
                               scipy=scipy.__version__, system=sys.platform, device="CPU")
    meta["driver"] = {f: digest(ROOT / "tools" / f) for f in ("inputs015.py", "run015.py")}
    print(meta["pairing"])
    with _heldout.seed_noise(pool):
        meta["noise"] = base.seed_noise_variance_stacked.__name__
        args = g, pool.margins, base._estimate, seal(meta)
        refs, _ = block("reference", "corrected", plans[0][:, :21], *args)
        cells, ids = [{}, {}], [{}, {}]
        for i, k in enumerate(KINDS):
            cells[i][k], ids[i][k] = block(f"{i}_{k}", k, plans[i], *args)
        result = gate(refs, {k: cells[i][k] for i, k in enumerate(KINDS)}, meta["targets"])
        print(result)
        save(OUT / "primary.json", result)
        if result["passed"]:
            for i, k in enumerate(reversed(KINDS)):
                cells[i][k], ids[i][k] = block(f"{i}_{k}", k, plans[i], *args)
                require(ids[i]["naive"] == ids[i]["corrected"], "unpaired draws")
            meta["paired_identical_draws"] = [len(x["naive"]) for x in ids]
    save(OUT / "results.json", dict(meta=meta, gate=result, refs=refs, cells=cells))


if __name__ == "__main__":
    main()
