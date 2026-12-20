"""021 只验证 S 输入、历史摘要和抽样计划。"""
from collections import Counter
import json
import os
import platform

import numpy as np
import scipy

from freeze017 import (BANK, ROOT, SOURCE, digest, parts, plans017, require, setup, sha, verify)
from run015 import save

OUT = ROOT/"runs/report021"
LOCK = OUT/"lock.json"
POOL = BANK/"pool.npz"
TDA = ROOT/"runs/report017"/SOURCE
PRIOR = ROOT/"reports/020"
PINS = ["247cc83d51fd3a9281c76fee3c37e1f5d78de06c1c194f1d3c7cb1ee2817c4d4",
        "1a573c29ee1fe217c59c6bb4b3426fc6cc12e1b73ed6a0a96cb514c2fe63662a"]
TASK = "95a57cded4655e90d0fa3133802f247432bfa09a3f4345e4a62d9305b44a2f77"
PINS_OLD = {
    "020/TASK.md":"872aaaba3f21b6cb02972d7cfcdf6ba67bba51eef8e1cf9b797a9c1806d4ddb1",
    "020/checks.json":"c2127ca92b3dc858759c9b33d8844f8d2436c86b5a593d8215011ba4d7785d5f",
    "020/repeat.csv":"06b54c96e77ee4d20a617ab49e34bf8118aba77f5d66881438a48545ef1c8146",
    "019/repeat.csv":"2244b2fa86fba80d7a2cd227abf351c4016255d4bd1f3fc69761161960956bfe"}
WORKERS = 3
GROUPS = ("I","J","swap","B1","B2","B3")


def expand(row, other):
    a,b = map(int,row[:2])
    require(a in (0,1) and tuple(other[:2])==(1-a,b), "wrong other key")
    ref, old, i, g, _ = parts(row)
    ref2, _, i2, g2, _ = parts(other)
    j = np.sort(np.r_[i,g])
    require(np.array_equal(ref,ref2) and np.array_equal(j,np.sort(np.r_[i2,g2])), "ref or J")
    m = np.setdiff1d(np.arange(300),old)
    result = np.r_[a,b,ref,m,i,g,j,i2]
    validate(result,old)
    return result


def split(row):
    blocks = row[222:242].reshape(4,5)
    return row[22:222],dict(I=blocks[0],J=row[242:262],swap=row[262:],
                            B1=blocks[1],B2=blocks[2],B3=blocks[3])


def validate(row,old):
    require(len(row)==267,"width")
    m,g = split(row)
    j = g["J"]
    require(np.array_equal(m,np.setdiff1d(np.arange(300),old)) and len(set(old))==100,"M")
    require(np.array_equal(np.sort(np.r_[row[2:22],j]),np.arange(40)) and np.all(np.diff(j)>0),"J")
    require(np.array_equal(np.sort(row[222:242]),j) and len(set(g["swap"]))==5
            and set(g["swap"])<set(j),"blocks")


def plans(raw,pins):
    base = plans017(raw)
    result, overlap, seen = [], Counter(), set()
    hits = np.zeros((4,40,300),dtype=bool)
    for a in (0,1):
        plan = np.asarray([expand(base[a][b],base[1-a][b]) for b in range(200)],dtype="<i8")
        old = np.c_[plan[:,:227],plan[:,242:262]]
        require(old.shape==(200,247) and sha(old)==pins[a],"020 plan")
        require(plan.shape==(200,267) and sha(plan)==PINS[a],"021 plan")
        for b,row in enumerate(plan):
            require(tuple(row[:2])==(a,b),"ordering")
            m,g = split(row)
            if not a:
                overlap[len(set(g["I"])&set(g["swap"]))] += 1
            for name in GROUPS:
                key = m.tobytes(),g[name].tobytes()
                require(key not in seen,"duplicate ordered slice")
                seen.add(key)
                if name not in ("I","J"):
                    hits[GROUPS.index(name)-2][np.ix_(g[name],m)] = True
        plan.setflags(write=False)
        result.append(plan)
    return result, [overlap[k] for k in range(6)], [int(x.sum()) for x in (*hits,hits.any(0))]


def frozen(create=False):
    task = ROOT/"reports/021/TASK.md"
    verify(task if task.exists() else ROOT/"CODEX_NEXT.md",TASK)
    for path,pin in PINS_OLD.items():
        verify(ROOT/"reports"/path,pin)
    prev = json.loads((PRIOR/"checks.json").read_bytes())
    old = prev["frozen"]
    verify(ROOT/"runs/report020/lock.json",prev["lock_sha256"])
    require(json.loads((ROOT/"runs/report020/lock.json").read_bytes())==old,"020 lock")
    for key,path in (("scripts",ROOT/"tools"),("csv_sha256",PRIOR)):
        for name,pin in prev[key].items():
            verify(path/name,pin)
    for path in (POOL,TDA):
        verify(path,old["files"][path.name])
    meta,raw = setup()
    require(meta["bank"]==old["bank"] and meta["code"]==old["source"] and meta["url"]==old["data"],"bank")
    plan,overlap,distinct = plans(raw,old["plan_sha256"])
    scripts = {p.name:digest(p) for p in (ROOT/"tools").glob("*021.py")}
    deps = {p.name:digest(p) for p in (ROOT/"tools").glob("*0[12][0-9].py")
            if 15<=int(p.stem[-3:])<=20 and not p.name.startswith("test_")}
    lock = dict(task_sha256=TASK,history=PINS_OLD,lock020=prev["lock_sha256"],source=meta["code"],
        data=meta["url"],bank=meta["bank"],unit=old["inputs"]["S"],scripts=scripts,dependencies=deps,
        inputs={p.name:old["files"][p.name] for p in (POOL,TDA)},plan020=old["plan_sha256"],
        plan_sha256=PINS,overlap_counts=overlap,distinct=distinct,
        environment=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
            platform=platform.system(),workers=WORKERS,device="CPU",
            threads=[os.getenv(k) for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")]),
        budget=dict(training=0,attribution=0,downloads=0,paid=0,swap=400,blocks=1200,reused=800),
        design="S[0] only. nested stacked. float64 CLIP=2 Q=2000. m=200. 020 I and J reused. no R",
        rule="C only. g=100*(mean5/mean20-1) fixed M,J. retain iff e0>0,e1>0,swapped<0 else stop",
        failure="200 pairs all cells, abs(den)>1e-12, diagonal matches 020 within 1e-12 pp. else incomplete",
        checks="conflicting binding or hash halts. strict difference signs. synchronized b. ddof=1. no refit",
        order="swap receipt and decision before B1 B2 B3. mean of four scores. no pooled readout")
    if create:
        require(not LOCK.exists() and not (OUT/"lock.sha256").exists(),"existing lock")
        OUT.mkdir(parents=True,exist_ok=True)
        save(LOCK,lock)
        (OUT/"lock.sha256").write_text(digest(LOCK),encoding="ascii")
    verify(LOCK,(OUT/"lock.sha256").read_text(encoding="ascii"))
    require(json.loads(LOCK.read_bytes())==lock,"lock drift")
    print("021 verified",digest(LOCK),distinct,overlap,flush=True)
    return lock,plan


if __name__=="__main__":
    frozen(True)
