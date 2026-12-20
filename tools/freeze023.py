"""023 预注册。此模块不访问 QNLI 输出库。"""
import hashlib
import json
import os
import platform
import subprocess
import sys

import numpy as np
import scipy

from inputs015 import CODE, DATA, ROOT, SRC, digest, require, verify
from run015 import save, seal

OUT = ROOT/"runs/report023"
LOCK = OUT/"lock.json"
TASK = "275eb7a4b9fc1071725dc9c2b4742b20b481947a678d19a6b6d570e3a4209b52"
HISTORY = {
    "022/TASK.md":"037a92b3b9bd977b0fdf56819c838ccef1d4f635054a6e84e03ef8694003f6ab",
    "022/checks.json":"64a7b49d0dc2bf4b20c0574970835e69f090033330bf236703fb69b4c9e9e8d5",
    "022/repeat.csv":"ce4e8304edd2b9e027b58f7a7f6b5633215b0772a674659e7132a1f2d31a362a",
    "021/repeat.csv":"916fd3084755d7c847e4bd0cb458b48e627995acae35cdf0d6f64aef2f460836",
    "020/repeat.csv":"06b54c96e77ee4d20a617ab49e34bf8118aba77f5d66881438a48545ef1c8146"}
FILES = {"pool.npz":"28af92131ebbbe4f6de719785944b018ef009e56266f849c730cd49e8fb96502",
         "pool_tda_trak5.npz":"94bd4d098131d29f3fb472bc567bd05de21ab1047cfa0e4c906a879c11cd81dd"}
PINS = ["246ac571d4a81a9157f74053212f5ffb4279c34dc533744c93bca5c87b1e6d06",
        "4fc11ea3fc18fde5b0f3774051167fc31683976c8f7c5a39ad6097f0a8068f3d"]
PANELS = ("M","L","Rhalf")
GROUPS = ("I","B1","B2","B3","J")
WORKERS = 3


def predict(m,lam):
    def beta(r):
        t = lam/r
        return (0.5*t+0.75*t*t)/(m-1)+0.75*t*t/(m*(r-1))
    return 100*((1+beta(5))/(1+beta(20))-1)


def upstream():
    def git(*args):
        return subprocess.check_output(["git","-C",SRC,*args])
    require(git("rev-parse","HEAD").decode().strip()==CODE and not git("status","--porcelain"),"vendor")
    sys.path[:0] = [str(SRC/"src"),str(SRC/"paper")]
    manifest = "banks-manifest.json"
    plot = "paper/plotdata/fig2.json"
    files = {f:git("show","HEAD:"+f) for f in (manifest,plot,"docs/hf-dataset-card.md")}
    doc = json.loads(files[manifest])
    require(doc["url"]=="https://huggingface.co/datasets/corrected-lds/data/resolve/"+DATA and
            all(doc["banks"]["qnli"][k]==v for k,v in FILES.items()),"manifest")
    data = json.loads(files[plot])
    preds = {}
    for name,tda,expected in (("qnli","pool_tda_trak5",.18777943860856183),
                              ("cifar10","pool_tda_trak10",3.4301459729446515)):
        line, = [x for x in data["fig2"]["a"]["series"] if x["bank"]==name and x["tda"]==tda]
        lam = line["lambda_median"]
        require(lam==expected,"published median")
        a,b = predict(100,lam),predict(200,lam)
        preds[name] = dict(tda=tda,lambda_median=lam,g100=a,g200=b,p=a-b,
                           lower=.5*(a-b),upper=1.5*(a-b))
    return dict(source=CODE,url=doc["url"],bank=data["banks"]["qnli"],predictions=preds,
                upstream={f:hashlib.sha256(x).hexdigest() for f,x in files.items()})


def sha(arr):
    return hashlib.sha256(np.asarray(arr,dtype="<i8",order="C").tobytes()).hexdigest()


def split(row):
    panels = dict(M=row[2:202],L=row[202:302],Rhalf=row[302:402])
    groups = dict(zip(GROUPS[:4],row[402:].reshape(4,5)),J=np.arange(20))
    return panels,groups


def validate(row,m):
    panels,groups = split(row)
    require(len(row)==422 and np.array_equal(panels["M"],m) and
            np.array_equal(np.sort(row[202:402]),m) and
            all(np.all(np.diff(x)>0) for x in panels.values()),"panel")
    require(np.array_equal(np.sort(row[402:]),np.arange(20)) and
            all(np.all(np.diff(x)>0) for x in groups.values()),"groups")
    for names in (("M",),("L","Rhalf")):
        for labels in (GROUPS[:4],("J",)):
            counts = np.zeros((20,400),dtype=np.int8)
            for p in names:
                for k in labels:
                    counts[np.ix_(groups[k],panels[p])] += 1
            require(np.all(counts[:,m]==1) and counts.sum()==4000,"coverage")


def plans():
    panels = np.sort(np.random.default_rng([23,400]).permutation(400).reshape(2,200),axis=1)
    require(np.array_equal(np.sort(panels.ravel()),np.arange(400)),"disjoint")
    raw = []
    for a,m in enumerate(panels):
        plan = []
        for b in range(200):
            half = np.sort(np.random.default_rng([23,100,a,b]).permutation(m).reshape(2,100),axis=1)
            g = np.sort(np.random.default_rng([23,5,a,b]).permutation(20).reshape(4,5),axis=1)
            row = np.r_[a,b,m,half.ravel(),g.ravel()]
            validate(row,m)
            plan.append(row)
        arr = np.asarray(plan,dtype="<i8")
        require(arr.shape==(200,422) and sha(arr)==PINS[a],"plan hash")
        raw.append(arr)
    return raw


def mapping(raw):
    canonical,lookup,jobs = {},{},[]
    for a,plan in enumerate(raw):
        before = len(jobs)
        for b,row in enumerate(plan):
            require(tuple(row[:2])==(a,b),"row key")
            panels,groups = split(row)
            for p,m in panels.items():
                for k,g in groups.items():
                    key = a,b,p,k
                    identity = (m.tobytes(),g.tobytes())
                    uid = canonical.setdefault(identity,len(jobs))
                    if uid==len(jobs):
                        jobs.append(dict(key=key,m=m,g=g,deep=False,uses=0))
                    job = jobs[uid]
                    job["uses"] += 1
                    job["deep"] |= b in (0,199)
                    lookup[key] = uid
        require(len(jobs)-before==(2775,2782)[a],"distinct slices")
    require(len(lookup)==6000 and len(jobs)==5557,"budget")
    return lookup,jobs


def frozen(create=False):
    path = ROOT/"reports/023/TASK.md"
    verify(path if path.exists() else ROOT/"CODEX_NEXT.md",TASK)
    for f,h in HISTORY.items():
        verify(ROOT/"reports"/f,h)
    prior = json.loads((ROOT/"reports/022/checks.json").read_bytes())
    verify(ROOT/"runs/report022/lock.json",prior["lock_sha256"])
    deps = {**prior["frozen"]["dependencies"],**prior["frozen"]["scripts"]}
    for k,h in deps.items():
        verify(ROOT/"tools"/k,h)
    for k,h in prior["csv_sha256"].items():
        verify(ROOT/"reports/022"/k,h)
    meta = upstream()
    raw = plans()
    lookup,jobs = mapping(raw)
    scripts = {p.name:digest(p) for p in (ROOT/"tools").glob("*023.py")}
    lock = dict(**meta,task_sha256=TASK,history=HISTORY,scripts=scripts,dependencies=deps,
        inputs=FILES,plan_sha256=PINS,mapping_sha256=seal(list(lookup.items())),
        deep_unique=sum(j["deep"] for j in jobs),lock022=prior["lock_sha256"],
        environment=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
            platform=platform.system(),device="CPU",workers=WORKERS,
            threads=[os.getenv(k) for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")]),
        budget=dict(training=0,attribution=0,paid=0,downloads_max=2,logical=6000,unique=[2775,2782]),
        design="QNLI BERT TRAK-5 unit 0, nested stacked CLIP=2 float64 2000 queries, four paths of 4000 cells",
        rule="C only both panels g200>0, g100>1.5*g200, g100<2.5*g200, equality stops",
        mechanism="theta only both panels 0.5p<g100-g200<1.5p, p from published qnli lambda_median",
        order="score first, average four and halves then b, ratio last. 10 consecutive groups of 20. same b omitted",
        invalid="missing/nonfinite or abs(P mean)<=1e-12 incomplete. abs(g200)<=1e-12 factor NA. strict signs",
        failure="no reference or resampling. missing input incomplete. hash conflict stop. fallback W and fixed NA")
    if create:
        OUT.mkdir(exist_ok=True,parents=True)
        require(not LOCK.exists() and not (OUT/"lock.sha256").exists(),"already frozen")
        save(LOCK,lock)
        (OUT/"lock.sha256").write_text(digest(LOCK),encoding="ascii")
    verify(LOCK,(OUT/"lock.sha256").read_text(encoding="ascii"))
    require(json.loads(LOCK.read_bytes())==lock,"drift")
    print("023 verified",digest(LOCK),meta["predictions"],flush=True)
    return lock,lookup,jobs


if __name__=="__main__":
    frozen(True)
