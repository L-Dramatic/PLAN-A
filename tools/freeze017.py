"""017 运行前冻结。只访问历史公开表、输入摘要和固定作者源码。"""
import csv
import hashlib
import json
import os
import platform
import sys

import numpy as np
import scipy

from inputs015 import BANK, FILES, PLANS, ROOT, SRC, digest, require, setup, verify
from run015 import save

OUT = ROOT / "runs/report017"
LOCK = OUT / "lock.json"
SOURCE = "pool_tda_source_L3.npz"
PIN = "eda5c100d21479c53153e96a52626a11e319b03822013dc6823e13b0e8eff9b2"
TASK = "2c292ed376a0085ce927f8bcbd03930931cbbe151cbe9353688a2fdaba36fdc5"
HISTORY = {"015": "97b54ab6667e41b00a4eaaaa887b123b753369275c0ee41ee43986af1e5bcc71",
           "016": "3571b18815d2c3717d10db935d35bc797f212498f83a8c7f873ebdecf2f140f3"}
PINS = ["9367ac13ff7454b25f6be611af14ceab3160b5fac700dae5a74e9c665bf2879a",
        "8b572372656561d2243fba9f26c293debe30300c28f8e1e282e94bb0b1599f9e"]
FIXED = [1.3086694809972839, 1.2999454879371986]
WORKERS = 3


def history():
    tables = {}
    for r, sha in HISTORY.items():
        folder = ROOT / "reports" / r
        verify(folder / "checks.json", sha)
        checks = json.loads((folder / "checks.json").read_bytes())
        verify(folder / "TASK.md", checks.get("frozen", checks)["task_sha256"])
        for key, path in (("scripts", ROOT / "tools"), ("csv_sha256", folder)):
            for f, h in checks[key].items():
                verify(path / f, h)
        with (folder / "repeat.csv").open(encoding="utf8") as f:
            tables[r] = list(csv.DictReader(f))
        require([(int(x["stream"]), int(x["b"])) for x in tables[r]] ==
                [(s, b) for s in range(2) for b in range(200)], "history keys")

    def col(r, key):
        return np.array([float(x[key]) for x in tables[r]]).reshape(2, 200)

    def rms(x):
        return np.sqrt((x*x).mean(axis=1)).tolist()

    n, c, ref = [col("016", k) for k in ("T_N", "T_C", "R_T")]
    diag = {}
    for key, k in zip(("corrected", "reference"), FIXED):
        actual = col("015", key)[0].mean()/col("015", "naive")[0].mean()
        require(abs(actual-k) < 1e-12, "015 constants")
        diag[key] = dict(k=float(actual), formula=rms(k*n-c), reference=rms(k*n-ref),
                         closer=(abs(k*n-ref) < abs(c-ref)).sum(axis=1).tolist())
    return diag


def sha(a):
    return hashlib.sha256(a.astype("<i8", copy=False).tobytes()).hexdigest()


def parts(row):
    ref, masks, est, cal, order = row[2:22], row[22:122], row[122:127], row[127:142], row[142:]
    require(len(row) == 442 and np.array_equal(np.sort(np.r_[ref, est, cal]), np.arange(40)),
            "seed partition")
    require(len(set(masks)) == 100 and min(masks) >= 0 and max(masks) < 300 and
            np.array_equal(np.sort(order), np.arange(300)), "mask partition")
    return ref, masks, est, cal, order


def plans017(old):
    plans = []
    for s in range(2):
        rows = []
        for b, base in enumerate(old[s]):
            require(base[0] == b, "b order")
            rng = np.random.default_rng([17, s, b])
            remaining = np.setdiff1d(np.arange(40), np.r_[base[1:21], base[-5:]])
            row = np.r_[s, base, rng.permutation(remaining), rng.permutation(300)]
            parts(row)
            rows.append(row)
        a = np.asarray(rows, dtype="<i8")
        require(a.shape == (200, 442) and sha(a) == PINS[s] and
                sha(a[:, 1:127]) == PLANS[s] and np.array_equal(a[:, 1:127], old[s]), "draws")
        a.setflags(write=False)
        plans.append(a)
    require(np.array_equal(plans[0][:, 1:22], plans[1][:, 1:22]), "reference mismatch")
    return plans


def resources(plans):
    # 每个格子标记一个已有的训练结果。只返回去重计数。
    used = np.zeros((3, 40, 300), dtype=bool)
    for plan in plans:
        for row in plan:
            ref, masks, est, cal, _ = parts(row)
            used[0, cal] = True
            used[1][np.ix_(est, masks)] = True
            used[2, ref] = True
    return dict(calibration=int(used[0].sum()), estimation=int(used[1].sum()),
                reference=int(used[2].sum()), union=int(used.any(axis=0).sum()))


def frozen(create=False):
    task = ROOT / "reports/017/TASK.md"
    verify(task if task.exists() else ROOT / "CODEX_NEXT.md", TASK)
    diag = history()
    meta, old = setup()
    manifest = json.loads((SRC / "banks-manifest.json").read_bytes())
    require(manifest["banks"]["cifar10"][SOURCE] == PIN, "SOURCE pin")
    for f, h in FILES.items():
        verify(BANK / f, h)
    plans = plans017(old)
    lock = dict(task_sha256=TASK, history_sha256=HISTORY, appendix_A=diag,
        source=meta["code"], data=meta["url"], bank=meta["bank"], git_sha=meta["git_blob_sha256"],
        expected={**FILES, SOURCE: PIN}, plan_sha256=PINS, original_sha256=list(PLANS),
        scripts={f: digest(ROOT / "tools" / f) for f in
                 ("freeze017.py", "run017.py", "metrics017.py")},
        environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
            system=sys.platform, device="CPU", workers=WORKERS,
            threads={k: os.getenv(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}),
        config=dict(E="ekfac[0]", S="source_L3[0]", B=200, streams=2, clip=2, noise="nested/stacked",
                    dtype="float64", queries=2000, R=[20, 300], I=[5, 100], G=[15, 300],
                    seed_partition="pairwise disjoint, all 40 each row", grid=[3, 3], history=FIXED),
        budget=dict(training=0, attribution=0, new_files=[SOURCE], L=400, E_naive=3600,
                    S_reference=200, S_naive=400, S_corrected=400, noise=400),
        distinct=resources(plans),
        rules=dict(K="L / mean(nine naive E cells), invalid nonfinite or abs(M)<=1e-12",
                   W="N_S * sqrt(1+nanmedian(h/(v-h/15))/5), abs(den)<1e-12 -> NaN",
                   primary="both streams n=200 and RMSE(Q,R_S) - RMSE(C_S,R_S) < 0",
                   secondary="both streams n=200 and RMSE(Q,R_S) - RMSE(W,R_S) < 0",
                   scoring="R_S scoring only, ddof=1, ties <=1e-12, linear quantiles, no pooling"))
    if create:
        OUT.mkdir(exist_ok=True, parents=True)
        require(not LOCK.exists() and not (OUT / "lock.sha256").exists(), "lock exists")
        save(LOCK, lock)
        (OUT / "lock.sha256").write_text(digest(LOCK), encoding="ascii")
    verify(LOCK, (OUT / "lock.sha256").read_text(encoding="ascii"))
    require(json.loads(LOCK.read_bytes()) == lock, "lock drift")
    print("verified", digest(LOCK), lock["distinct"], diag)
    return lock, plans


if __name__ == "__main__":
    frozen(create=True)
