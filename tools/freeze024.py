"""024 只读验证历史输入，生成完整计划与事前锁。"""
import csv
import json
import os
import platform

import numpy as np
import scipy

from freeze023 import (FILES, GROUPS, PANELS, ROOT, digest, predict, require, save,
                       seal, sha, upstream, verify)

OUT = ROOT/"runs/report024"
LOCK = OUT/"lock.json"
BANK = ROOT/"runs/report023/qnli"
WORKERS = 3
HISTORY = {"TASK.md":"275eb7a4b9fc1071725dc9c2b4742b20b481947a678d19a6b6d570e3a4209b52",
           "checks.json":"c353cf0967af452dddbcea4a103dfadc0e5c00ff56a197af821e99b696168cf6",
           "repeat.csv":"d3d15de4d7c9b65096cae1a21544d6f108037cd64e389122c1bcc99430930876"}
TASK = "9fca198c7fe33d2cee8064865409593ef393833f79a19ec6cff65cb9ada540ac"
PLAN = "88d04283b2d457da516dc3ce945e06fd331f713dd49afdbb2d636513977e7822"
X,Y = .02910784099781072,.01903624571428786
V = (.00951812285714393,.014000448072526428,.01903624571428786)
LO,HI = .011759285464835179,.016518346893407143
P = .0038623320170350084
BOOT = [24,25]
NBOOT = 50000


def historical():
    with (ROOT/"reports/023/repeat.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    data = {(int(z["a"]),int(z["b"]),z["panel"],z["group"]):float(z["C"]) for z in rows}
    require(len(data)==len(rows)==6000,"023 keys")
    def pooled(panels):
        x = np.array([[[data[a,b,p,k] for k in GROUPS] for p in panels]
                      for a in range(2) for b in range(200)])
        return 100*(x[:,:,:4].mean(2).mean(1).mean()/x[:,:,4].mean(1).mean()-1)
    x,y = pooled(PANELS[1:]),pooled(("M",))
    lam = .18777943860856183
    f,g = predict(200,lam),predict(400,lam)
    checks = [x,y,y/2,(3*y-x)/2,y,(V[0]+V[1])/2,(V[1]+V[2])/2,f-g]
    require(max(abs(a-b) for a,b in zip(checks,[X,Y,*V,LO,HI,P],strict=True))<=1e-10,"forecast")
    return dict(x=X,y=Y,points=list(V),bounds=[LO,HI],median=lam,g200=f,g400=g,p=P)


def split(row):
    return (dict(M=np.arange(400),L=row[1:201],Rhalf=row[201:401]),
            dict(zip(GROUPS[:4],row[401:].reshape(4,5)),J=np.arange(20)))


def validate(row,b):
    require(row.shape==(421,) and row[0]==b,"key")
    panels,groups = split(row)
    require(np.array_equal(np.sort(row[1:401]),panels["M"]) and
            all((np.diff(v)>0).all() for v in panels.values()),"panels")
    require(np.array_equal(np.sort(row[401:]),groups["J"]) and
            all((np.diff(v)>0).all() for v in groups.values()),"groups")
    for parts in (("M",),PANELS[1:]):
        for keys in (GROUPS[:4],("J",)):
            cover = np.zeros((20,400),dtype=np.int8)
            for p in parts:
                for k in keys:
                    cover[np.ix_(groups[k],panels[p])] += 1
            require((cover==1).all(),"8000")
    return panels,groups


def plans():
    rows,lookup,ids,jobs = [],{},{},[]
    for b in range(200):
        half = np.sort(np.random.default_rng([24,200,b]).permutation(400).reshape(2,200),axis=1)
        group = np.sort(np.random.default_rng([24,5,b]).permutation(20).reshape(4,5),axis=1)
        row = np.r_[b,half.ravel(),group.ravel()]
        rows.append(row)
        panels,groups = validate(row,b)
        for p,m in panels.items():
            for k,g in groups.items():
                key = b,p,k
                identity = (tuple(m),tuple(g))
                uid = ids.setdefault(identity,len(ids))
                if uid==len(jobs):
                    jobs.append(dict(key=key,m=m,g=g,uses=0,deep=False))
                jobs[uid]["uses"] += 1
                jobs[uid]["deep"] |= b in (0,199)
                lookup[key] = uid
    arr = np.asarray(rows,dtype="<i8")
    require(arr.shape==(200,421) and sha(arr)==PLAN and len(lookup)==3000 and len(jobs)==2783,"plan")
    return arr,lookup,jobs


def frozen(create=False):
    task = ROOT/"reports/024/TASK.md"
    verify(task if task.exists() else ROOT/"CODEX_NEXT.md",TASK)
    old = ROOT/"reports/023"
    for name,h in HISTORY.items():
        verify(old/name,h)
    prev = json.loads((old/"checks.json").read_bytes())
    verify(ROOT/"runs/report023/lock.json",prev["lock_sha256"])
    for name,h in prev["csv_sha256"].items():
        verify(old/name,h)
    dependencies = {**prev["frozen"]["dependencies"],**prev["frozen"]["scripts"]}
    for name,h in dependencies.items():
        verify(ROOT/"tools"/name,h)
    meta = upstream()
    for name,h in FILES.items():
        verify(BANK/name,h)
    _,lookup,jobs = plans()
    lock = dict(task_sha256=TASK,history=HISTORY,lock023=prev["lock_sha256"],source=meta["source"],
        url=meta["url"],upstream=meta["upstream"],bank=meta["bank"],inputs=FILES,
        scripts={p.name:digest(p) for p in (ROOT/"tools").glob("*024.py")},dependencies=dependencies,
        plan_sha256=PLAN,mapping_sha256=seal(list(lookup.items())),deep_unique=sum(j["deep"] for j in jobs),
        predictions=historical(),environment=dict(python=platform.python_version(),numpy=np.__version__,
            scipy=scipy.__version__,platform=platform.system(),device="CPU",workers=WORKERS,
            threads=[os.getenv(k) for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")]),
        budget=dict(training=0,attribution=0,paid=0,downloads=0,unique=2783,logical=3000),
        design="QNLI BERT TRAK5 unit 0, nested stacked CLIP=2 float64, 2000 queries, 4 x 8000 per b",
        rule="g400 C only. strict bounds both positive retain. tie stop. predicted points never updated",
        mechanism="paired g200-g400 theta within (0.5p,1.5p). W fixed within subset only",
        order="scores then blocks and halves then b then ratio. synchronized leave-one and batches 10x20",
        bootstrap=dict(seed=BOOT,n=NBOOT,chunk=1000,draws=200,replace=True,quantile="linear"),
        pairing="q200-q400 vs all off diagonals, population sd",
        invalid="missing/nonfinite or abs(mean P)<=1e-12 incomplete. no resampling to replace failures",
        failure="preserve invalid rows. fallback W and fixed NA. stop on digest or binding mismatch")
    stamp = OUT/"lock.sha256"
    if create:
        OUT.mkdir(parents=True,exist_ok=True)
        require(not LOCK.exists() and not stamp.exists(),"already frozen")
        save(LOCK,lock)
        stamp.write_text(digest(LOCK),encoding="ascii")
    verify(LOCK,stamp.read_text(encoding="ascii"))
    require(json.loads(LOCK.read_bytes())==lock,"drift")
    print("024 verified",digest(LOCK),lock["predictions"],lock["deep_unique"],flush=True)
    return lock,lookup,jobs


if __name__=="__main__":
    frozen(True)
