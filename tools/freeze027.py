"""027 声明、采样和事前锁。冻结时不载入训练或归因数组。"""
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
OUT = ROOT/"runs/report027"
SRC = ROOT/"vendor/corrected-lds015"
LOCK = OUT/"lock.json"
BANKS = ("cifar10",)
ATTR = ("S","E","P")
METHODS = ("T","T_F","T_beta","T_L","T_JK","T_J")
B,M,R,Q,CHUNK = 2048,100,5,2000,32
CODE = "3cccdeab679bbcd5597ddecfb5be3ec04904e1c7"
DATA = "8aabc7644540c272f5c10d88df608de6774a0657"
TASK = "94f8cc78a7d5bf48eeedc964fe4d197266377bb3ca38fc7e256be36519f4a5a7"
HISTORY = {
    "reports/026/TASK.md":"9cb932ec0468e86a0fce78e305bb2e7e2725b31b8d3c78024a1a281cf50f156e",
    "reports/026/checks.json":"843f252587c6d994693ba2557c29d672b71ecf87ff87f03cd7e2f87566a2a4fb",
    "reports/026/repeat.csv":"21533d06ec04b89bd5cdb5fa732a0a110a9020e1c18d192b7333d6bda1fd7cab",
    "reports/026/summary.csv":"905d57a3ed64973fdb054b15f7b023e1ce6bac81d9c938b6f61818c2a537eca5",
    "reports/026/decomposition.csv":"7b8bb62b084736300aed42bbb98c0b0a43a0e8dc6b8d369336da88db62a35d0c",
    "tools/score025.py":"6719f08d95ef9b07f26f369594b3d7006e2751af8094161788f4cc37cf466685",
}
FILES = {
    "report015/cifar10/pool.npz":"28f4eabb9fca617ec9d45bd32fd3e95d8217acb66ec1df2ee555096fb1b620b1",
    "report017/pool_tda_source_L3.npz":"eda5c100d21479c53153e96a52626a11e319b03822013dc6823e13b0e8eff9b2",
    "report015/cifar10/pool_tda_ekfac.npz":"596cb9ceeb6aab0692d6a11db556c81f7008789af5ef181d6fd0e7a9afba83c3",
    "report016/pool_tda_trak10.npz":"f7ad32146e22b06c07af39d33944c6dc2e15ac3c5fd3754920cf5296943dd49c",
}
PIN = "2cd229cdcf303725e2da77d0a69df2540d419370844555c0f7f8d9d2d33a9fce"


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
    size,total,k = 300,40,0
    rows = []
    for b in range(B):
        a = np.random.default_rng([27,k,b,0]).integers(size,size=M,dtype=np.int64)
        u = np.random.default_rng([27,k,b,1]).integers(total,size=(M,R),dtype=np.int64)
        rows.append(np.r_[b,a,u.ravel(order="C")])
    arr = np.asarray(rows,dtype="<i8")
    check(arr.shape==(2048,601) and sha(arr)==PIN,"plan")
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
    return {p.name:digest(p) for p in (ROOT/"tools").glob("*027.py")}


def frozen(create=False):
    path = ROOT/"reports/027/TASK.md"
    check(digest(path if path.exists() else ROOT/"CODEX_NEXT.md")==TASK,"task")
    for p,h in HISTORY.items():
        check(digest(ROOT/p)==h,p)
    test = json.loads((OUT/"tests.json").read_bytes())
    check(test["scripts"]==scripts() and test["passed"],"synthetic tests")
    stamps,source_files = upstream()
    rows = plan()
    lock = dict(task_sha256=TASK,history=HISTORY,scripts=scripts(),tests_sha256=seal(test),
        source=CODE,data=DATA,upstream=source_files,inputs=FILES,stamps=stamps,
        environment=dict(system=platform.system(),python=platform.python_version(),numpy=np.__version__,
            scipy=scipy.__version__,device="CPU",threads=[os.getenv(k) for k in
            ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")]),
        plan=sha(rows),methods=list(METHODS),attributes=list(ATTR),unit=0,
        rng="int64 default_rng([27,0,b,0]) M draws, [27,0,b,1] M x r draws, replacement, shared Q S E P",
        target="Pearson across all 300 subsets with unadjusted mean Y over 40 copies, then mean over Q",
        budget=dict(banks=1,B=B,m=M,r=R,Q=Q,chunk=CHUNK,score_calls=3*B,training=0,attribution=0,
                    downloads=0,paid=0),
        rule="S and E paired squared mean error TJ minus each control incl clipped JK. all 10 upper<0 retain, any lower>0 stop, else insufficient. +/-3 sample SE",
        diagnostics="P and mean of three squared gaps G separate. simultaneous leave one block of 32, common offset, raw JK. no rescue",
        failure="incomplete affected items on missing/nonfinite or mismatch. no redraw or drop. missing P does not affect S E. all pairs needed for G",
        export="UTF8 LF shortest roundtrip CSV, NA if unavailable. summary,repeat,comparison,gaps,leave_one,checks.json",
        prior="historical bank and published 026 known, no formal 027 results seen before freeze")
    stamp = OUT/"lock.sha256"
    if create:
        check(not LOCK.exists() and not stamp.exists(),"existing lock")
        save(LOCK,lock)
        stamp.write_text(digest(LOCK),encoding="ascii")
    check(digest(LOCK)==stamp.read_text(encoding="ascii")==seal(lock),"lock")
    print("verified",seal(lock),lock["plan"],flush=True)
    return lock,rows


if __name__=="__main__":
    frozen(True)
