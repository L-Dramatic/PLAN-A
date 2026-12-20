"""026 声明、采样和事前锁。冻结时不载入训练或归因数组。"""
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
OUT = ROOT/"runs/report026"
SRC = ROOT/"vendor/corrected-lds015"
LOCK = OUT/"lock.json"
BANKS = ("cifar10","qnli")
METHODS = ("T","T_F","T_beta","T_L","T_J")
B,M,R,Q,CHUNK = 2048,100,5,2000,32
CODE = "3cccdeab679bbcd5597ddecfb5be3ec04904e1c7"
DATA = "8aabc7644540c272f5c10d88df608de6774a0657"
TASK = "9cb932ec0468e86a0fce78e305bb2e7e2725b31b8d3c78024a1a281cf50f156e"
HISTORY = {
    "reports/025/TASK.md":"49150cfb487a8f50874e2c5010abfdd5c0b522319775a36faa425ee28fc4d5cc",
    "reports/025/checks.json":"e73a8b00dc4adbbef57126d3bee5f14f44de5323d3024f40e32b2e72f4543b5b",
    "reports/025/blocks.csv":"46f63f246224da0f1161fbc712ce39ebf1ecffc040d55fdf1a5778371bf19f52",
    "reports/025/methods.csv":"1a64dbd283f1e0d4aee98f19add325476cd9fb7ca33d113743611ef295d406d2",
    "tools/score025.py":"6719f08d95ef9b07f26f369594b3d7006e2751af8094161788f4cc37cf466685",
    "tools/sim025.py":"49e82687445147e4943d4f3fd8decefc3191f6459ee8d4e36ba4bd4454df1f37"}
FILES = {
    "cifar10":{"report015/cifar10/pool.npz":"28f4eabb9fca617ec9d45bd32fd3e95d8217acb66ec1df2ee555096fb1b620b1",
               "report016/pool_tda_trak10.npz":"f7ad32146e22b06c07af39d33944c6dc2e15ac3c5fd3754920cf5296943dd49c"},
    "qnli":{"report023/qnli/pool.npz":"28af92131ebbbe4f6de719785944b018ef009e56266f849c730cd49e8fb96502",
            "report023/qnli/pool_tda_trak5.npz":"94bd4d098131d29f3fb472bc567bd05de21ab1047cfa0e4c906a879c11cd81dd"}}
PINS = ("8ed81213ac283a3d90905f678196e10aa5838b79b993c058e801aa340449f61d",
        "785e0854e3ac68560eaad0e169488d50f56d2098dd6d0c4d3ab3b5623e736f89")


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


def plan(k):
    size,total = ((300,40),(400,20))[k]
    rows = []
    for b in range(B):
        a = np.random.default_rng([26,k,b,0]).integers(size,size=M,dtype=np.int64)
        u = np.random.default_rng([26,k,b,1]).integers(total,size=(M,R),dtype=np.int64)
        rows.append(np.r_[b,a,u.ravel(order="C")])
    arr = np.asarray(rows,dtype="<i8")
    check(arr.shape==(2048,601) and sha(arr)==PINS[k],"plan")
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
    for bank,paths in FILES.items():
        for p,h in paths.items():
            check(doc["banks"][bank][Path(p).name]==h,"manifest")
    return {k:json.loads(files[plot])["banks"][k] for k in BANKS},{k:hashlib.sha256(v).hexdigest()
                                                              for k,v in files.items()}


def scripts():
    return {p.name:digest(p) for p in (ROOT/"tools").glob("*026.py")}


def frozen(create=False):
    path = ROOT/"reports/026/TASK.md"
    check(digest(path if path.exists() else ROOT/"CODEX_NEXT.md")==TASK,"task")
    for p,h in HISTORY.items():
        check(digest(ROOT/p)==h,p)
    test = json.loads((OUT/"tests.json").read_bytes())
    check(test["scripts"]==scripts() and test["passed"],"synthetic tests")
    stamps,source_files = upstream()
    plans = {name:plan(k) for k,name in enumerate(BANKS)}
    lock = dict(task_sha256=TASK,history=HISTORY,scripts=scripts(),tests_sha256=seal(test),
        source=CODE,data=DATA,upstream=source_files,inputs=FILES,stamps=stamps,
        environment=dict(system=platform.system(),python=platform.python_version(),numpy=np.__version__,
            scipy=scipy.__version__,device="CPU",threads=[os.getenv(k) for k in
            ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")]),
        plans={name:sha(arr) for name,arr in plans.items()},methods=list(METHODS),
        rng="int64 default_rng([26,k,b,0]) M draws, [26,k,b,1] M x r draws, replacement, shared Q",
        target="mean Pearson across all 2000 columns of X and unadjusted conditional mean Y over all rows",
        budget=dict(banks=2,B=B,m=M,r=R,Q=Q,chunk=CHUNK,score_calls=4096,training=0,attribution=0,
                    downloads=0,paid=0,replay025=16384000),
        rule="CIFAR primary, QNLI separate. paired squared mean error TJ minus each other method. all upper<0 retain, any lower>0 stop, else insufficient. +/-3 sample SE",
        diagnostics="64 synchronous omissions of 32 b. signed U,V_ind,V_cross,K. stable median split of lambda ddof=0. no rescue",
        failure="missing/nonfinite or bad input incomplete per bank. no dropping or redrawing. other bank unchanged")
    stamp = OUT/"lock.sha256"
    if create:
        check(not LOCK.exists() and not stamp.exists(),"existing lock")
        save(LOCK,lock)
        stamp.write_text(digest(LOCK),encoding="ascii")
    check(digest(LOCK)==stamp.read_text(encoding="ascii")==seal(lock),"lock")
    print("verified",seal(lock),lock["plans"],flush=True)
    return lock,plans


if __name__=="__main__":
    frozen(True)
