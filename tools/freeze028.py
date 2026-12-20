"""028 声明、采样和事前锁。冻结时不载入训练或归因数组。"""
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"runs/report028"
SRC = ROOT/"vendor/corrected-lds015"
LOCK = OUT/"lock.json"
BANKS = ("cifar10",)
ATTR = ("S","E","P")
CONFIG = {"A":[250,2],"B":[100,5],"Bp":[100,5]}
B,Q,CHUNK = 2048,2000,32
CODE = "3cccdeab679bbcd5597ddecfb5be3ec04904e1c7"
DATA = "8aabc7644540c272f5c10d88df608de6774a0657"
TASK = "ee39274fd12f3928def6a5c940788b428594f5eeabdadb4d44deb0aa067a17e3"
HISTORY = {
    "reports/027/TASK.md": "94f8cc78a7d5bf48eeedc964fe4d197266377bb3ca38fc7e256be36519f4a5a7",
    "reports/027/checks.json": "63d0a70a720fbe363ae8717c58c2c409f748dd8b4a81728e2e49cdd4f2f070d2",
    "reports/027/repeat.csv": "ce022f90043107f351ffe48c743818b02e4a66db5f380ab616bdf07783f5e22c",
    "reports/027/comparison.csv": "46a141a4728fe23469ea7dc52af4e26a497ed9637d20e9241885980af5dbc85a",
    "reports/027/gaps.csv": "ecfe47b9b42aa1af7da78ca39c993c5291be705b16ef8a9100de65190b9a3a67",
    "tools/score025.py": "6719f08d95ef9b07f26f369594b3d7006e2751af8094161788f4cc37cf466685",
    "tools/predict027.py": "a4e65ddb6ebda6c41d3ae6e8ab95ebc9e9ff2f68875aac36697015a53e6a8dd6"
}
FILES = {
    "report015/cifar10/pool.npz":"28f4eabb9fca617ec9d45bd32fd3e95d8217acb66ec1df2ee555096fb1b620b1",
    "report017/pool_tda_source_L3.npz":"eda5c100d21479c53153e96a52626a11e319b03822013dc6823e13b0e8eff9b2",
    "report015/cifar10/pool_tda_ekfac.npz":"596cb9ceeb6aab0692d6a11db556c81f7008789af5ef181d6fd0e7a9afba83c3",
    "report016/pool_tda_trak10.npz":"f7ad32146e22b06c07af39d33944c6dc2e15ac3c5fd3754920cf5296943dd49c",
}
PIN = "b7aa8aef4255592f2d09a991795e4837283ed3d89acddf3d1d1f052326b39225"


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def encode(x):
    return (json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()


def seal(x):
    return hashlib.sha256(encode(x)).hexdigest()


def sha(x):
    return hashlib.sha256(np.asarray(x,dtype="<i8").tobytes()).hexdigest()


def save(path,obj):
    check(not path.exists(),"existing "+path.name)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(encode(obj))
    tmp.replace(path)


def confirm(path,obj):
    if not path.exists():
        save(path,obj)
    check(path.read_bytes()==encode(obj),"drift "+path.name)


def plan():
    rows = []
    for b in range(2048):
        a = np.random.default_rng([28,0,b,0]).integers(300,size=250,dtype=np.int64)
        u = np.random.default_rng([28,0,b,1]).integers(40,size=(250,5),dtype=np.int64)
        v = np.random.default_rng([28,0,b,2]).integers(40,size=(100,5),dtype=np.int64)
        rows.append(np.r_[b,a,u.ravel(),v.ravel()])
    arr = np.asarray(rows,dtype="<i8")
    check(arr.shape==(2048,2001) and sha(arr)==PIN,"plan")
    return arr


def upstream():
    def git(*args):
        return subprocess.check_output(["git","-C",SRC,*args])
    check(git("rev-parse","HEAD").decode().strip()==CODE and not git("status","--porcelain"),"source")
    sys.path[:0] = [str(SRC/"src"),str(SRC/"paper")]
    manifest,card,plot = "banks-manifest.json","docs/hf-dataset-card.md","paper/plotdata/fig2.json"
    files = {f:git("show","HEAD:"+f) for f in (manifest,card,plot)}
    doc = json.loads(files[manifest])
    check(doc["url"]=="https://huggingface.co/datasets/corrected-lds/data/resolve/"+DATA and
          b"CC BY-SA 4.0" in files[card],"source metadata")
    for p,h in FILES.items():
        check(doc["banks"]["cifar10"][Path(p).name]==h,"manifest")
    return {k:json.loads(files[plot])["banks"][k] for k in BANKS},{k:hashlib.sha256(v).hexdigest()
                                                              for k,v in files.items()}


def scripts():
    return {p.name:digest(p) for p in (ROOT/"tools").glob("*028.py")}


def frozen(create=False,with_plan=True):
    path = ROOT/"reports/028/TASK.md"
    check(digest(path if path.exists() else ROOT/"CODEX_NEXT.md")==TASK,"task")
    for p,h in HISTORY.items():
        check(digest(ROOT/p)==h,p)
    test = json.loads((OUT/"tests.json").read_bytes())
    check(test["scripts"]==scripts() and test["passed"],"synthetic tests")
    stamps,source_files = upstream()
    rows = plan() if with_plan else None
    lock = dict(task_sha256=TASK,history=HISTORY,scripts=scripts(),tests_sha256=seal(test),
        source=CODE,data=DATA,upstream=source_files,inputs=FILES,stamps=stamps,
        environment=dict(system=platform.system(),python=platform.python_version(),numpy=np.__version__,
            scipy=scipy.__version__,device="CPU",threads=[os.getenv(k) for k in
            ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")]),
        plan=PIN,methods=["T"],attributes=list(ATTR),unit=0,
        rng="int64 default_rng([28,0,b,k]) k=0 subset a, 1 u, 2 v. A all a first two u, B first 100 all u, Bp first 100 all v. shared Q S E P",
        target="mean Pearson across Q with conditional mean over 40 copies on 300 subsets",
        budget=dict(banks=1,B=B,config=CONFIG,reads=500,Q=Q,chunk=CHUNK,score_calls=9*B,training=0,
                    attribution=0,downloads=0,paid=0),
        rule="delta=G_A-G_B. p=(-3C0g+.75C2g)/500. paired squared loss vs h0=0 and h1 independent plus -sign(p)*delta. all upper<0 retain, any lower>0 stop, else insufficient. +/-3 sample SE",
        diagnostics="h2=-.6*2.5226670588675015e-5. leave one block of 32. shared B and Bp, swapped copies, distinct b. variance, squared bias, floor and clipping, extremes",
        boundary="lambda/(3r) bins <.8,[.8,.95),[.95,1),=1,(1,1.05],(1.05,1.2],>1. theta diagnostic only",
        failure="missing, undefined, drift or nonfinite invalidates affected results. missing A/B/attr incomplete, Bp separate, no redraw",
        export="UTF8 LF roundtrip CSV summary repeat comparison pairing leave_one. checks.json forecast.json. NA unavailable",
        prior="existing bank, 027 and appendix known. no 028 simulated results seen")
    stamp = OUT/"lock.sha256"
    if create:
        check(not LOCK.exists() and not stamp.exists(),"existing lock")
        save(LOCK,lock)
        stamp.write_text(digest(LOCK),encoding="ascii")
    check(digest(LOCK)==stamp.read_text(encoding="ascii")==seal(lock),"lock")
    print("verified",seal(lock),lock["plan"],flush=True)
    return lock,rows


UNITS = dict(S=("source_L3","single-trajectory",1,30),E=("ekfac","single-member",1,30),
             P=("trak10","separated-avg-eq15",10,50))


def validate(i,pool,tda,x,sub):
    check(tda.dataset==pool.dataset=="cifar10" and
          (tda.method,tda.inner,tda.e_features,tda.R_tda)==UNITS[i],"unit")
    check(np.array_equal(pool.train_idx,tda.train_idx) and np.array_equal(pool.query_idx,tda.query_idx)
          and sub==tda.subsets_sha16,"pairing")
    check(x.shape==(tda.M,tda.Q)==(300,Q) and np.array_equal(x,tda.g[0])
          and tda.g.dtype==x.dtype==np.float64 and np.isfinite(x).all(),"predictions")


def load(lock):
    from _harness import bank_stamp
    from corrected_lds import load_pool,load_pool_tda,predictions_tda
    from corrected_lds.banks.artifacts import subsets_digest

    def path(p):
        f = ROOT/"runs"/p
        check(f.is_file() and digest(f)==FILES[p],"input "+f.name)
        return f

    yfile,*files = FILES
    pool = load_pool(path(yfile))
    y = pool.margins
    stamp = bank_stamp(pool)
    sub = subsets_digest(pool.subsets)
    check(stamp==lock["stamps"]["cifar10"] and pool.seed_mode=="nested"
          and y.shape==(40,300,Q) and y.dtype==np.float64 and np.isfinite(y).all(),"bank")
    y.setflags(write=False)
    xs,units,failed = {},{},{}
    for i,p in zip(ATTR,files,strict=True):
        try:
            tda = load_pool_tda(path(p))
            x = predictions_tda(pool,tda,[0])
            validate(i,pool,tda,x,sub)
            xs[i] = x.copy()
            xs[i].setflags(write=False)
            units[i] = list(UNITS[i])
            del tda,x
        except (OSError,ValueError,AssertionError) as e:
            print(i,"incomplete",e)
            failed[i] = type(e).__name__
    receipt = dict(lock=seal(lock),files=FILES,units=units,member=0,stamp=stamp,
                   subset_sha16=sub,matched=True,finite=True,dtype="float64",seed_mode="nested",
                   shape=list(y.shape),available=list(xs),failed=failed)
    confirm(OUT/"inputs.json",receipt)
    return xs,y,receipt


if __name__=="__main__":
    frozen(True)
