"""030 声明、采样和事前锁。冻结时不载入训练或归因数组。"""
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
OUT = ROOT/"runs/report030"
SRC = ROOT/"vendor/corrected-lds015"
LOCK = OUT/"lock.json"
BANKS = ("qnli",)
ATTR = ("E","Tn","P")
CONFIG = {"A":[250,2],"B":[100,5]}
B,Q,CHUNK = 2048,2000,32
CODE = "3cccdeab679bbcd5597ddecfb5be3ec04904e1c7"
DATA = "8aabc7644540c272f5c10d88df608de6774a0657"
TASK = "9ff47f4f640f7f18666b47519c823551a320e284b8adf92a462a5a1ec739b402"
HISTORY = {
    "reports/029/TASK.md": "76f026df580a4308154529fb5e8695c66a88eb41cd4fca6a9cb0372625212e43",
    "reports/029/checks.json": "b7def62006690d4b9127dd213bcf357e31020fc42e58b71bcac19368acbb1f9e",
    "reports/029/repeat.csv": "7e0f33f30d6d032a6591708f3bd515b8d61849a25b38d96e5f8c1d6d90e6fd5a",
    "reports/029/pilot.csv": "60c7c1803cb34e4a9e12ada3173093cc25f05d32e94ba74f1eb33903d67d455c",
    "reports/029/summary.csv": "2168bb672d3d419b968b20cd35465a3c3af86af6805fad46efbb1821fe015be8",
    "tools/forecast028.py": "5def1e472b1751907e19695316a0ab774dec48cbb1df6f58920a68dc4c6a80e2",
    "tools/predict028.py": "bb2122071ed4685fe37e0f55ca66b539b510b5b3c89d1f9d60af7f79b258a163"
}
FILES = {
    "report023/qnli/pool.npz": "28af92131ebbbe4f6de719785944b018ef009e56266f849c730cd49e8fb96502",
    "report023/qnli/pool_tda_trak5.npz": "94bd4d098131d29f3fb472bc567bd05de21ab1047cfa0e4c906a879c11cd81dd",
    "report030/qnli/pool_tda_ekfac.npz": "b071423edf9c06bf62099d69126af1e75092c9a19511b2341c18497a0b8f3161",
    "report030/qnli/pool_tda_tracin.npz": "adf89927909b119cd92e6ad25eb36ae024a44c0c3b2f99a69415b4a6dd1d3fd3"
}
PIN = "3ec4b0cf2643c3a417386f4d76497efbbf0a6bdcc5ab95ae353d3e271f95257d"
URL = "https://huggingface.co/datasets/corrected-lds/data/resolve/"+DATA+"/qnli/"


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
    rows=[]
    for b in range(2048):
        a=np.random.default_rng([30,b,0]).integers(400,size=250,dtype=np.int64)
        u=np.random.default_rng([30,b,1]).integers(20,size=(250,5),dtype=np.int64)
        rows.append(np.r_[b,a,u.ravel(order="C")])
    arr=np.asarray(rows,dtype="<i8")
    check(arr.shape==(2048,1501) and sha(arr)==PIN,"plan")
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
        check(doc["banks"]["qnli"][Path(p).name]==h,"manifest")
    return {k:json.loads(files[plot])["banks"][k] for k in BANKS},{k:hashlib.sha256(v).hexdigest()
                                                              for k,v in files.items()}


def scripts():
    return {p.name:digest(p) for p in (ROOT/"tools").glob("*030.py")}


def frozen(create=False,with_plan=True):
    path = ROOT/"reports/030/TASK.md"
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
        plan=PIN,methods=["T"],attributes=list(ATTR),unit=0,url=URL,
        rng="int64 default_rng([30,b,0]) 250 draws from 400, [30,b,1] 250x5 from 20, replacement, shared E Tn P all Q. A first two columns, B first 100 rows",
        target="Pearson across 400 subsets with conditional mean over 20 copies, Q=2000. k=100 or 2000 own query means",
        budget=dict(B=B,config=CONFIG,reads=500,Q=Q,chunk=CHUNK,score_calls=6*B,training=0,
                    attribution=0,downloads_max=2,paid=0),
        forecast="C(k)=(1-alpha)C(Q)+alpha C(1), alpha=(Q-k)/[k(Q-1)]. L=(rC0+C1+C2/(r-1))/500. p=(-3C0+.75C2)/500",
        rule="G(2000) paired squared forecast loss vs h0=0 and h1=sum of singles averaged over pairs. also -sign(p)*delta. upper<0 all retain, lower>0 any stop else insufficient, +/-3 sample SE",
        diagnostics="short=-3C0/500, scale=-.6L5. 64 omissions. G and P reversal, H vs A B, pairing, rank, floor, variance and squared bias",
        failure="missing G member incomplete. keep available subsets of methods. no redraw, no change of unit, no nonfinite or zero variance",
        export="UTF8 LF roundtrip summary repeat comparison pairing leave_one checks.json forecast.json. NA unavailable",
        prior="023 and 026 QNLI and TRAK-5 known, 028 and 029 known. 030 plan hash checked, no 030 scores seen")
    stamp = OUT/"lock.sha256"
    if create:
        check(not LOCK.exists() and not stamp.exists(),"existing lock")
        save(LOCK,lock)
        stamp.write_text(digest(LOCK),encoding="ascii")
    check(digest(LOCK)==stamp.read_text(encoding="ascii")==seal(lock),"lock")
    print("verified",seal(lock),lock["plan"],flush=True)
    return lock,rows


UNITS = dict(E=("ekfac","single-member",1,20),Tn=("tracin","single-trajectory",1,20),
             P=("trak5","separated-avg-eq15",5,20))


def acquire(lock):
    """仅由冻结后的显式命令触发。任何同名冲突留在原地。"""
    from corrected_lds.banks.hub import download
    import socket
    import time
    socket.setdefaulttimeout(120)
    for i,p in zip(("Y","P","E","Tn"),FILES,strict=True):
        f = ROOT/"runs"/p
        if f.exists():
            check(digest(f)==FILES[p],"conflict "+i)
            print(i,"verified",f.stat().st_size)
            continue
        if i in ("Y","P"):
            print(i,"missing")
            continue
        for trial in range(3):
            check(not f.exists(),"conflict")
            try:
                download(lock["url"]+f.name,f,FILES[p])
                check(digest(f)==FILES[p],"hash")
                confirm(OUT/("fetch_"+i+".json"),dict(size=f.stat().st_size,sha256=digest(f)))
                print(i,"verified",f.stat().st_size)
                break
            except (OSError,SystemExit) as e:
                event = dict(method=i,error=type(e).__name__,code=getattr(e,"code",None)
                             if isinstance(getattr(e,"code",None),int) else None)
                save(OUT/("failed_"+str(time.time_ns())+".json"),event)
                print(event)
                time.sleep(2)


def load(lock):
    from _harness import bank_stamp
    from corrected_lds import load_pool,load_pool_tda,predictions_tda
    from corrected_lds.banks.artifacts import subsets_digest
    def path(p):
        f = ROOT/"runs"/p
        check(f.is_file() and digest(f)==FILES[p],"input "+f.name)
        return f
    yp,pp,ep,tp = FILES
    pool = load_pool(path(yp))
    y = pool.margins
    stamp,sub = bank_stamp(pool),subsets_digest(pool.subsets)
    check(stamp==lock["stamps"]["qnli"] and pool.seed_mode=="nested" and pool.dataset=="qnli"
          and pool.n==50000 and pool.alpha==.5 and y.shape==(20,400,Q)
          and y.dtype==np.float64 and np.isfinite(y).all(),"bank")
    y.setflags(write=False)
    xs,units,failed = {},{},{}
    for i,p in zip(ATTR,(ep,tp,pp),strict=True):
        try:
            tda = load_pool_tda(path(p))
            x = predictions_tda(pool,tda,[0])
            meta = (tda.method,tda.inner,tda.e_features,tda.R_tda)
            print(i,meta)
            check(tda.dataset=="qnli" and meta==UNITS[i],"unit")
            check(np.array_equal(pool.train_idx,tda.train_idx) and np.array_equal(pool.query_idx,tda.query_idx)
                  and sub==tda.subsets_sha16,"pairing")
            check(x.shape==(tda.M,tda.Q)==(400,Q) and np.array_equal(x,tda.g[0])
                  and tda.g.dtype==x.dtype==np.float64 and np.isfinite(x).all(),"predictions")
            xs[i] = x.copy()
            xs[i].setflags(write=False)
            units[i] = list(meta)
            del tda,x
        except (OSError,ValueError,AssertionError) as e:
            print(i,"incomplete",e)
            failed[i] = type(e).__name__
    check(xs,"no method")
    receipt = dict(lock=seal(lock),files=FILES,units=units,member=0,stamp=stamp,subset_sha16=sub,
                   matched=True,finite=True,dtype="float64",seed_mode="nested",shape=list(y.shape),
                   available=list(xs),failed=failed,downloads={p.stem:json.loads(p.read_bytes())
                   for p in OUT.glob("fetch_*.json")},attempt_errors=[json.loads(p.read_bytes())
                   for p in sorted(OUT.glob("failed_*.json"))])
    confirm(OUT/"inputs.json",receipt)
    return xs,y,receipt


if __name__=="__main__":
    if sys.argv[1:]==["--fetch"]:
        acquire(frozen()[0])
    else:
        frozen(True)
