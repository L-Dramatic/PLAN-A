"""019 历史审计与冻结。此阶段只核对已有结果与输入。"""
import json
import os
import platform

import numpy as np
import scipy

from freeze016 import TRAK
from freeze018 import (BANK, FILES, KEYS, ORIGINAL, PIN, PINS, PLANS, PRIOR, ROOT,
                       SOURCE, WORKERS, digest, historical, parts, plan_checks,
                       plans017, prior_table, require, setup, sha, verify)
from run015 import save, seal

OUT = ROOT / "runs/report019"
LOCK = OUT / "lock.json"
TASK = "87640b8ba4fe892d83cd6d78d52b0c4fd288e2fc12964812ee1fbc7b0d2635cc"
OLD = {**PRIOR, "018": "666aa23444e27e3233cba0480e8dba5e0fc66d014b1d58c2f764734c515c2741"}
PINS19 = ["8e9fb1af184c5e60d4088728fd3d825064a681ff39c48087958587bbb55b05b4",
          "9c400a405f24421324c8cb932ba03ad5ce09ea9ae47b885e56d53fe2b1cbf13e"]
PATHS = {"pool.npz": BANK / "pool.npz", SOURCE: ORIGINAL / SOURCE,
         TRAK: ROOT / "runs/report016" / TRAK}
SCRIPTS = ("freeze019.py", "run019.py", "components019.py", "metrics019.py")


def appendix():
    def col(tag, field):
        old = prior_table(tag, [field])
        return np.array([float(old[k][field]) for k in KEYS]).reshape(2, 200)
    def bridge(v, f):
        return 6/np.pi*np.arcsin(np.clip(2*f*np.sin(np.pi*np.clip(v, -1, 1)/6), -1, 1)/2)
    def rms(e):
        return np.sqrt((e*e).mean(1))
    u = np.sqrt(1+col("018", "lambda5")/5)
    require(np.max(abs(u-col("018", "u"))) <= 1e-12, "u")
    out = {}
    for x, ref in (("E", col("015", "reference")), ("T", col("016", "R_T"))):
        n, k, v, f, c = [col("016", x+"_"+a) for a in ("N", "Tauk", "U", "F", "C")]
        require(max(np.max(abs(z)) for z in
                    (v-(101*n-3*k)/98, bridge(v, f)-c, col("018", "W500_"+x)-u*n)) <= 1e-12,
                "history formula")
        d = dict(below=(u*n < c).sum(1).tolist())
        for label, y in zip("AVDW", (bridge(n, f), bridge(v, u), bridge(n, u), u*n)):
            d[label] = dict(rmse=rms(y-ref).tolist(), reduction=(1-rms(y-ref)/rms(c-ref)).tolist())
        out[x] = d
    c, w, ref = col("017", "C_S"), col("018", "W500_S"), col("017", "R_S")
    out["S"] = dict(below=(w < c).sum(1).tolist(), under=(c < ref).sum(1).tolist(),
                    worsened=((c < ref) & (abs(w-ref) > abs(c-ref))).sum(1).tolist())
    return out


def split(row):
    ref, m, i, g, _ = parts(row)
    j = np.sort(np.r_[i, g])
    require(len(i) == 5 and len(j) == len(ref) == 20 and set(i) <= set(j)
            and not set(j) & set(ref) and len(set(m)) == 100, "isolation")
    return ref, m, i, j


def audit(plans, checks):
    counts = historical(plans, checks)
    path = ROOT / "runs/report018"
    if (path / "scalars").is_dir():
        pin = checks["018"]["lock_sha256"]
        verify(path / "lock.json", pin)
        for s, b in KEYS:
            name = f"W500_{s}_{b}"
            data = json.loads((path / "scalars" / (name+".json")).read_bytes())
            require(data.pop("sha256") == seal(data) and
                    data["binding"] == [pin, name, sha(plans[s][b])], "018 binding")
        counts["018"] = len(KEYS)
    return counts


def plans_and_counts(old):
    plans = plans017(old)
    plan_checks(plans)
    hits = np.zeros((4, 40, 300), dtype=bool)
    for s, plan in enumerate(plans):
        rows = []
        for b, row in enumerate(plan):
            ref, m, i, j = split(row)
            require(np.array_equal(j, np.setdiff1d(np.arange(40), ref)), "complement")
            rows.append(np.r_[s, b, ref, m, i, j])
            hits[0][np.ix_(i, m)] = True
            hits[1][np.ix_(j, m)] = True
            hits[2, i] = True
            hits[3, ref] = True
        a = np.asarray(rows, dtype="<i8")
        require(a.shape == (200, 147) and sha(a) == PINS19[s], "plan019")
        require(np.array_equal(a[:, 1:127], old[s]), "original order")
    return plans, dict(zip(("r5", "r20", "P", "R", "union"),
                            [int(a.sum()) for a in hits]+[int(hits.any(0).sum())]))


def validate():
    checks = {}
    for tag, pin in OLD.items():
        folder = ROOT / "reports" / tag
        verify(folder / "checks.json", pin)
        c = checks[tag] = json.loads((folder / "checks.json").read_bytes())
        verify(folder / "TASK.md", c.get("frozen", c)["task_sha256"])
        for key, base in (("scripts", ROOT / "tools"), ("csv_sha256", folder)):
            for name, h in c[key].items():
                verify(base / name, h)
    require(checks["015"]["inputs"]["draws_sha256"] == list(PLANS) ==
            checks["016"]["frozen"]["draws"] == checks["017"]["frozen"]["original_sha256"] and
            PINS == checks["017"]["frozen"]["plan_sha256"] == checks["018"]["frozen"]["plan017"],
            "draws")
    return checks


def frozen(create=False):
    task = ROOT / "reports/019/TASK.md"
    verify(task if task.exists() else ROOT / "CODEX_NEXT.md", TASK)
    checks = validate()
    meta, old = setup()
    plans, counts = plans_and_counts(old)
    inputs = {"pool.npz": FILES["pool.npz"], SOURCE: PIN, TRAK: checks["016"]["verified_sha256"][TRAK]}
    for f, path in PATHS.items():
        verify(path, inputs[f])
    require(checks["015"]["inputs"]["verified_sha256"]["pool.npz"] == inputs["pool.npz"] and
            checks["017"]["verified_sha256"][SOURCE] == PIN and
            meta["url"] == checks["018"]["frozen"]["data"], "inputs")
    lock = dict(task_sha256=TASK, checks=OLD, files=inputs, source=meta["code"], data=meta["url"],
        bank=meta["bank"], repeat={r: v["csv_sha256"]["repeat.csv"] for r, v in checks.items()},
        plan_sha256=PINS19, plan017=PINS, row_keys=sha(np.array(KEYS)), distinct=counts,
        environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
            platform=platform.system(), device="CPU", workers=WORKERS,
            threads={k: os.getenv(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}),
        scripts={f: digest(ROOT / "tools" / f) for f in SCRIPTS},
        budget=dict(training=0, attribution=0, downloads=0, S5=400, S20=400, T5=0, T20=400, P=400),
        settings=dict(S="source_L3[0]", T="trak10[0]", noise="nested/stacked", clip=2,
                      dtype="float64", m=100, queries=2000, reference="reused only after verification"),
        rule="S only. Both streams n5=n20=200, A-C RMSE delta5<0 and delta20>0 for reversal",
        failure="missing pairs incomplete; both delta5 negative only: low budget; else stop",
        invalid="retain missing; tiny abs(d)<1e-12; keep negatives; ties <=1e-12; fallback abs(rho)<=1e-12",
        conventions="sample sd, population MSE, b synchronized, Z vs P only for S5")
    if create:
        print("history", audit(plans, checks))
        print("appendix", appendix())
        OUT.mkdir(parents=True, exist_ok=True)
        require(not LOCK.exists() and not (OUT / "lock.sha256").exists(), "existing lock")
        save(LOCK, lock)
        (OUT / "lock.sha256").write_text(digest(LOCK), encoding="ascii")
    verify(LOCK, (OUT / "lock.sha256").read_text(encoding="ascii"))
    require(json.loads(LOCK.read_bytes()) == lock, "freeze drift")
    print("verified", digest(LOCK), counts)
    return lock, plans


if __name__ == "__main__":
    frozen(create=True)
