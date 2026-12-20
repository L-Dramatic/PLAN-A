"""025 验收、冻结和断点运行。无真实数据加载入口。"""
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

from audit025 import distribution
from metrics025 import tables
from sim025 import BLOCKS, N, SIZES, block, predictions, require

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"runs/report025"
LOCK = OUT/"lock.json"
AUDIT = OUT/"acceptance.json"
PARTS = OUT/"parts"
TASK = "49150cfb487a8f50874e2c5010abfdd5c0b522319775a36faa425ee28fc4d5cc"
HISTORY = {
    "024/TASK.md":"9fca198c7fe33d2cee8064865409593ef393833f79a19ec6cff65cb9ada540ac",
    "024/checks.json":"f6b75a7a37b944c72f7985904ed4c42e568894c2d8111514b29a2f90f369172e",
    "024/repeat.csv":"0e73cf4242c4953ac83856cfb5055e142bd1fa72914ffd210df7a87a8d4032fc",
    "023/repeat.csv":"d3d15de4d7c9b65096cae1a21544d6f108037cd64e389122c1bcc99430930876"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode(x):
    return (json.dumps(x,sort_keys=True,allow_nan=False,indent=2)+"\n").encode()


def save(path,obj):
    require(not path.exists(),"existing "+path.name)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(encode(obj))
    tmp.replace(path)


def scripts():
    return {p.name:digest(p) for p in (ROOT/"tools").glob("*025.py")}


def acceptance():
    OUT.mkdir(parents=True,exist_ok=True)
    require(not AUDIT.exists() and not LOCK.exists(),"already checked")
    run = subprocess.run([sys.executable,"-B","-m","unittest","discover","-s","tools","-p",
                          "test_*025.py","-v"],cwd=ROOT,capture_output=True,encoding="utf8")
    print(run.stderr)
    tests = [x.split()[0] for x in run.stderr.splitlines() if x.endswith(" ... ok")]
    require(run.returncode==0 and tests and f"Ran {len(tests)} tests" in run.stderr,"unit tests")
    raw = json.loads(run.stdout)
    checks = distribution()
    ok = max(a["max_standardized"] for a in checks.values())<=7
    save(AUDIT,dict(tests=tests,distribution=checks,reconstruction=raw,raw_queries=16512,
                     preflight="first mock reconstruction failed on constant Lcv SE, 256 raw queries before fix",
                     m=31,tau=.33,noise=.8,scripts=scripts(),passed=bool(ok)))
    require(ok,"distribution sanity")
    print("accepted",digest(AUDIT))


def jobs():
    return [(i,j,m,b) for i in range(2) for j in range(3) for m in SIZES for b in range(BLOCKS)]


def frozen(create=False):
    task = ROOT/"reports/025/TASK.md"
    require(digest(task if task.exists() else ROOT/"CODEX_NEXT.md")==TASK,"task")
    for name,h in HISTORY.items():
        require(digest(ROOT/"reports"/name)==h,name)
    audit = json.loads(AUDIT.read_bytes())
    require(audit["passed"] and scripts()==audit["scripts"],"acceptance")
    lock = dict(task_sha256=TASK,history=HISTORY,scripts=scripts(),acceptance_sha256=digest(AUDIT),
        environment=dict(python=platform.python_version(),numpy=np.__version__,system=platform.system(),
            dependencies=["Python standard library","NumPy"],device="CPU",workers=1,
            threads=[os.getenv(k) for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")]),
        predictions=predictions(),blocks=BLOCKS,n=N,rng="default_rng [25,i,j,m,b,0] L,G,U then [25,i,j,m,b,r] K",
        common="L chi2(m-1), G standard_normal, U chi2(m-2). K chi2(m*(r-1)) independent for 5 and 20",
        formula="D=max(V-H/r,V/4), T=clip(B/sqrt(A*D)), beta=(.5t+.75t^2)/(m-1)+.75t^2/(m*(r-1))",
        scoring="5 only: t=H/(r*D), f=(1-T^2)/(2*(m-1)), clip T/(1+beta), T*(1+f), T*(1+f)/(1+beta), T*(m-2)/(m-1)",
        truth="a=-tau*(1-tau^2)/(2*(m-1)), d=tau*beta(lambda/r), p=a+d, e=T-tau-(B-tau)+tau*(A+V-H/r-2)/2",
        rule="4 main cells, 12 signed midpoint margins all >3 block SE retain, any < -3 SE stop, else unresolved",
        screen="raw MSE, Q=1 or 32 consecutive groups of 2000 per block. Q2000 TJ<T all main, high TJ vs beta,F below -3SE",
        failure="invalid core, failed acceptance or missing blocks incomplete. no substitution or extra blocks",
        budget=dict(raw_audit=16512,formal=147456000,training=0,attribution=0,downloads=0,paid=0))
    stamp = OUT/"lock.sha256"
    if create:
        require(not LOCK.exists() and not stamp.exists() and not PARTS.exists(),"existing run")
        save(LOCK,lock)
        stamp.write_text(digest(LOCK),encoding="ascii")
    require(digest(LOCK)==stamp.read_text(encoding="ascii") and encode(lock)==LOCK.read_bytes(),"lock")
    print("025 lock",digest(LOCK),flush=True)
    return lock


def checkpoint(folder,pin,key,compute=None):
    path = folder/("_".join(map(str,key))+".json")
    binding = [pin,*key,5,20]
    if not path.exists():
        require(compute is not None,"missing "+path.name)
        start = time.perf_counter()
        rows = compute(*key)
        obj = dict(binding=binding,rows=rows,seconds=time.perf_counter()-start)
        save(path,dict(obj=obj,sha256=hashlib.sha256(encode(obj)).hexdigest()))
    receipt = json.loads(path.read_bytes())
    obj = receipt["obj"]
    require(receipt["sha256"]==hashlib.sha256(encode(obj)).hexdigest() and
            obj["binding"]==binding,"binding")
    return obj


def collect(lock):
    pin = digest(LOCK)
    receipts = [checkpoint(PARTS,pin,key) for key in jobs()]
    require(len(list(PARTS.glob("*.json")))==len(receipts)==1152,"budget")
    rows = [z for obj in receipts for z in obj["rows"]]
    for key,obj in zip(jobs(),receipts,strict=True):
        require([tuple(z[k] for k in ("i","j","m","b","r")) for z in obj["rows"]]
                ==[(*key,5),(*key,20)],"identity")
    require(sum(z["n"] for z in rows)==lock["budget"]["formal"],"count")
    return tables(lock["predictions"],rows)


def run():
    lock = frozen()
    pin = digest(LOCK)
    PARTS.mkdir(exist_ok=True)
    start,cpu = time.perf_counter(),time.process_time()
    with np.errstate(invalid="raise",divide="raise",over="raise"):
        for n,key in enumerate(jobs(),1):
            checkpoint(PARTS,pin,key,block)
            if n%64==0:
                print("complete",n,flush=True)
    path = OUT/"timing.json"
    if not path.exists():
        save(path,dict(wall=time.perf_counter()-start,cpu=time.process_time()-cpu))
    gate,_ = collect(lock)
    path = OUT/"decision.json"
    if not path.exists():
        save(path,gate)
    require(path.read_bytes()==encode(gate),"decision")
    print(gate["primary"],gate["screen"],gate["passed"])


if __name__=="__main__":
    {"accept":acceptance,"freeze":lambda:frozen(True),"run":run}[sys.argv[1]]()
