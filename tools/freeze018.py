"""018 仅核对历史、冻结条件和预算。重建计划，不读取新预测结果。"""
import csv
import json
import os
import platform

import numpy as np
import scipy

from export017 import audit_plans
from freeze017 import (BANK, FILES, HISTORY, PIN, PINS, PLANS, ROOT, SOURCE, digest, parts,
                       plans017, require, setup, sha, verify)
from run015 import save, seal

OUT = ROOT / "runs/report018"
LOCK = OUT / "lock.json"
ORIGINAL = ROOT / "runs/report017"
TASK = "0bf9404af47800ab20d153b527beb17c94cf89c1e011defbf3e8949f4bd8e355"
PRIOR = {**HISTORY, "017": "74d7a07860e1287d76039238d310c2ce2d233850e85b5f67675c256c49a8a360"}
PINS18 = ["f3881e08304a35917b10afda7dab81095aa285f3092b41bfd0fab6564138c86c",
          "7717046684076b1f112ec45b0adee819047d054c3ba6148d7c1dc659db745a6a"]
KEYS = [(s, b) for s in range(2) for b in range(200)]
MAP = {"S": ("017", "N_S", "C_S", "R_S"), "E": ("015", "naive", "corrected", "reference"),
       "T": ("016", "T_N", "T_C", "R_T")}
WORKERS = 3


def keyed(rows):
    d = {}
    for row in rows:
        key = int(row["stream"]), int(row["b"])
        require(key not in d, "duplicate key")
        d[key] = row
    require(set(d) == set(KEYS), "missing or extra keys")
    return d


def prior_table(tag, columns):
    with (ROOT / "reports" / tag / "repeat.csv").open(encoding="utf8") as f:
        return keyed({k: r[k] for k in ("stream", "b", *columns)} for r in csv.DictReader(f))


def appendix():
    def read(tag):
        with (ROOT / "reports" / tag / "repeat.csv").open(encoding="utf8") as f:
            table = keyed(csv.DictReader(f))
        return lambda k: np.array([float(table[key][k]) for key in KEYS]).reshape(2, 200)

    e, t, s = map(read, PRIOR)
    u, k = np.sqrt(1+s("lambda")/5), s("K")
    result = {"K": k.mean(1).tolist(), "U": u.mean(1).tolist(),
              "corr": [float(np.corrcoef(k[i], u[i])[0, 1]) for i in range(2)]}
    for a, b, c in (("naive", "N_S", "T_N"), ("corrected", "C_S", "T_C"), ("reference", "R_S", "R_T")):
        result[a] = ((t(c) > s(b)) & (s(b) > e(a))).sum(axis=1).tolist()
    def rms(x):
        return np.sqrt((x*x).mean(axis=1))
    for name, (tag, n, c, r) in MAP.items():
        col = {"015": e, "016": t, "017": s}[tag]
        x, y = rms(col(c)-col(r)), rms(u*col(n)-col(r))
        result[name] = dict(C=x.tolist(), scaled=y.tolist(), relative=(1-y/x).tolist())
    d, w = s("L")-e("reference"), u*e("naive")-e("reference")
    result["direct_E"] = dict(L=rms(d).tolist(), W=rms(w).tolist(),
                              relative=(1-rms(d)/rms(w)).tolist(),
                              smaller=(abs(d) < abs(w)).sum(1).tolist())
    return result


def expanded(row):
    ref, m, i, g, h = parts(row)
    a = np.sort(np.r_[i, g])
    b = np.r_[m, h[~np.isin(h, m)][:150]]
    require(len(a) == 20 and not set(a) & set(ref) and set(i) <= set(a) and
            len(set(b)) == len(b) == 250 and np.array_equal(m, b[:100]), "D5000")
    return a, b


def plan_checks(plans):
    used = {name: np.zeros((40, 300), bool) for name in ("W500", "D4500", "D5000", "R", "QW5000")}
    for s, plan in enumerate(plans):
        large = []
        for b, row in enumerate(plan):
            require(tuple(row[:2]) == (s, b), "plan key")
            ref, m, i, g, _ = parts(row)
            a, masks = expanded(row)
            large.append(np.r_[s, b, ref, a, masks])
            used["W500"][np.ix_(i, m)] = True
            used["D4500"][g] = True
            used["D5000"][np.ix_(a, masks)] = True
            used["R"][ref] = True
        arr = np.asarray(large, dtype="<i8")
        require(arr.shape == (200, 292) and sha(arr) == PINS18[s], "expanded hash")
    used["QW5000"] = used["W500"] | used["D4500"]
    used["union"] = np.logical_or.reduce(list(used.values()))
    return {k: int(v.sum()) for k, v in used.items()}


def historical(plans, checks):
    audit = audit_plans(plans)
    for r in ("016", "017"):
        lock = checks[r]["lock_sha256"]
        root = ROOT / "runs" / ("report"+r)
        if not (root / "scalars").exists():
            continue
        verify(root / "lock.json", lock)
        count = 0
        for s, plan in enumerate(plans):
            for b, row in enumerate(plan):
                name = f"{s}_{b}" if r == "016" else f"{s}_{b}_N_S"
                rec = json.loads((root / "scalars" / (name+".json")).read_bytes())
                binding = [lock, name, sha(row[1:127])] if r == "016" else [lock, sha(row)]
                require(rec.pop("sha256") == seal(rec) and rec["binding"] == binding, "old binding")
                count += 1
        audit[r] = count
    return audit


def frozen(create=False):
    task = ROOT / "reports/018/TASK.md"
    verify(task if task.exists() else ROOT / "CODEX_NEXT.md", TASK)
    checks = {}
    for tag, pin in PRIOR.items():
        folder = ROOT / "reports" / tag
        verify(folder / "checks.json", pin)
        c = checks[tag] = json.loads((folder / "checks.json").read_bytes())
        verify(folder / "TASK.md", c.get("frozen", c)["task_sha256"])
        for key, base in (("scripts", ROOT / "tools"), ("csv_sha256", folder)):
            for name, h in c[key].items():
                verify(base / name, h)
    require(checks["015"]["inputs"]["draws_sha256"] == list(PLANS) ==
            checks["016"]["frozen"]["draws"] == checks["017"]["frozen"]["original_sha256"]
            and PINS == checks["017"]["frozen"]["plan_sha256"], "old plans")
    verify(BANK / "pool.npz", FILES["pool.npz"])
    verify(ORIGINAL / SOURCE, PIN)
    meta, old = setup()
    plans = plans017(old)
    lock = dict(task_sha256=TASK, checks=PRIOR, history={r: v["csv_sha256"]["repeat.csv"]
                for r, v in checks.items()}, original=list(PLANS), plan017=PINS, plan018=PINS18,
                row_keys=sha(np.array(KEYS)), keys="stream 0,1 x b 0..199", bank=meta["bank"],
                files={"pool.npz": FILES["pool.npz"], SOURCE: PIN}, source=meta["code"], data=meta["url"],
                environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                    platform=platform.system(), device="CPU", workers=WORKERS,
                    threads={k: os.getenv(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}),
                scripts={name: digest(ROOT / "tools" / name) for name in
                         ("freeze018.py", "run018.py", "audit018.py", "metrics018.py")},
                budget=dict(training=0, attribution=0, downloads=0, scale=400, D4500=400, D5000=400),
                settings=dict(method="source_L3[0]", noise="nested/stacked", clip=2, dtype="float64",
                              W500=[5, 100], D5000=[20, 250], D4500=[15, 300], reference=[20, 300]),
                rule="both streams separately n=200 and RMSE(W500_S,R_S)-RMSE(C_S,R_S)<0",
                failure="missing -> incomplete, otherwise any nonnegative delta -> stop; no exclusions or substitutes",
                conventions="tiny abs(d)<1e-12, keep negatives, ties <=1e-12, sample sd, population MSE",
                distinct=plan_checks(plans))
    if create:
        print("appendix", appendix())
        print("history", historical(plans, checks))
        OUT.mkdir(exist_ok=True, parents=True)
        require(not LOCK.exists() and not (OUT / "lock.sha256").exists(), "existing freeze")
        save(LOCK, lock)
        (OUT / "lock.sha256").write_text(digest(LOCK), encoding="ascii")
    verify(LOCK, (OUT / "lock.sha256").read_text(encoding="ascii"))
    require(json.loads(LOCK.read_bytes()) == lock, "freeze drift")
    print("verified", digest(LOCK), lock["distinct"])
    return lock, plans


if __name__ == "__main__":
    frozen(create=True)
