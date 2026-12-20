"""在获取 TRAK-10 前冻结设置。仅使用 015 表、固定代码与已核验输入。"""
import csv
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np
import scipy

from inputs015 import BANK, B, FILES, ROOT, SRC, digest, require, setup, verify
from run015 import save

OLD = ROOT / "reports/015"
OUT = ROOT / "runs/report016"
TRAK = "pool_tda_trak10.npz"
PIN = "f7ad32146e22b06c07af39d33944c6dc2e15ac3c5fd3754920cf5296943dd49c"
K = 1.3086694809972839
TOL = 1e-10
LOCK = OUT / "lock.json"


def prior():
    verify(OLD / "checks.json", "97b54ab6667e41b00a4eaaaa887b123b753369275c0ee41ee43986af1e5bcc71")
    old = json.loads((OLD / "checks.json").read_bytes())
    verify(OLD / "TASK.md", old["task_sha256"])
    for key, root in (("csv_sha256", OLD), ("scripts", ROOT / "tools")):
        for name, pin in old[key].items():
            verify(root / name, pin)
    with (OLD / "repeat.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    require([(int(r["stream"]), int(r["b"])) for r in rows] ==
            [(s, b) for s in range(2) for b in range(B)], "015 keys")
    n, c, ref = [np.array([float(r[k]) for r in rows]).reshape(2, B)
                 for k in ("naive", "corrected", "reference")]
    require(np.array_equal(*ref) and (n > 0).all(), "015 pairing")
    ratio = c.mean(1)/n.mean(1)
    require(abs(ratio[0]-K) <= 1e-12, "frozen k")

    def rms(x):
        return float(np.sqrt(np.mean(x*x)))

    x, y = n[0]-n[1], c[0]-c[1]
    diag = dict(wider=int(sum(abs(y) > abs(x))), rms_N=rms(x), rms_C=rms(y),
                rescaled=rms(y/1.309), streams=[])
    for s in (0, 1):
        z = c[s]/n[s]
        diag["streams"].append(dict(k=float(ratio[s]), mean_ratio=float(z.mean()),
            sd_ratio=float(z.std(ddof=1)), corr=float(np.corrcoef(n[s], c[s])[0, 1]),
            rmse_N=rms(n[s]-ref[s]), rmse_C=rms(c[s]-ref[s]),
            rmse_opposite=rms(ratio[1-s]*n[s]-ref[s]),
            min_abs_N=float(min(abs(n[s]-ref[s]))), max_abs_C=float(max(abs(c[s]-ref[s])))))
    return rows, diag


def frozen(create=False):
    rows, diag = prior()
    meta, plans = setup()
    for name, pin in FILES.items():
        verify(BANK / name, pin)
    manifest = json.loads((SRC / "banks-manifest.json").read_bytes())
    require(manifest["banks"]["cifar10"][TRAK] == PIN, "TRAK manifest")
    task = ROOT / "reports/016/TASK.md"
    task = task if task.exists() else ROOT / "CODEX_NEXT.md"
    verify(task, "4d8f2e9290e69c9e57b6e2f9984675390d2640fab62550ca0b1ef571692f831d")
    env = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
               system=sys.platform, device="CPU", threads={x: os.getenv(x) for x in
               ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")})
    lock = dict(task_sha256=digest(task), prior_checks=digest(OLD / "checks.json"),
        prior_repeat=digest(OLD / "repeat.csv"), diagnostics015=diag, environment=env,
        drivers={f: digest(ROOT / "tools" / f) for f in ("freeze016.py", "run016.py")},
        source=meta["code"], data=meta["url"], bank=meta["bank"], git_sha=meta["git_blob_sha256"],
        expected={**FILES, TRAK: PIN}, draws=meta["draws_sha256"], config=meta["parameters"],
        units=dict(E="EK-FAC [0]", T="TRAK-10 [0], 10 features"), k=K, tol=TOL,
        budget=dict(training=0, attribution=0, new_banks=[TRAK], references_T=200,
                    references_E=0, paired_draws=400, other_configs=0),
        split="20 reference seeds vs 5 from remaining 20, masks may overlap, shared plans",
        rule="Both streams separately n=200, A=RMS(k*N_T-C_T) < B=RMS(C_T-R_T) and A < D=RMS(C_T-N_T)",
        explanations="U-N, C-U, S=J(F_E*H(U_T)), theta=mean(a)*rho+Cov_pop(a,p)+mean(l)",
        conventions="ddof=1 across b, linear quantiles, no query filtering, |rho|<=1e-12 uses F=1")
    if create:
        OUT.mkdir(parents=True, exist_ok=True)
        require(not LOCK.exists() and not (OUT / "lock.sha256").exists(), "existing lock")
        save(LOCK, lock)
        (OUT / "lock.sha256").write_text(digest(LOCK), encoding="ascii")
    verify(LOCK, (OUT / "lock.sha256").read_text(encoding="ascii"))
    require(json.loads(LOCK.read_bytes()) == json.loads(json.dumps(lock)), "lock mismatch")
    print("lock", digest(LOCK), diag)
    return rows, plans, lock


if __name__ == "__main__":
    frozen(create=True)
