"""第 042 轮的只读输入、独立物理校验和事前封存。"""
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
import scipy
import numpy as np
from plan042 import signatures42, replay42, paired42
from appendix042 import forecast, OLD

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"runs/report042"
SRC=ROOT/"vendor/corrected-lds015"
BANK=ROOT/"runs/report015/cifar10"
sys.path[:0]=[str(SRC/"src"),str(SRC/"paper")]
CODE="3cccdeab679bbcd5597ddecfb5be3ec04904e1c7"
DATA="8aabc7644540c272f5c10d88df608de6774a0657"
CFG=((50,2),(50,3),(200,2),(200,3))
PINS={
"CODEX_NEXT.md":"f294fefcffec9deae86ba2db0fa64339efb2c49c182fa09ea50ba1fa7a5de532",
"reports/041/TASK.md":"873ab8b70d830a05067afa7e26e725a36ed2b96e909c71cc07a9892827973c9f",
"reports/041/summary.csv":"7b31f716f872856a95d44f2157ea57f0d9e8b12fb9c0b377cab245195b0b6d63",
"reports/041/checks.json":"d6ebebba64da5f321e323368e2bff5f7fc9b29fe92b4781ed7143656d5807f7a",
"runs/report015/cifar10/pool.npz":"28f4eabb9fca617ec9d45bd32fd3e95d8217acb66ec1df2ee555096fb1b620b1",
"runs/report015/cifar10/pool_tda_ekfac.npz":"596cb9ceeb6aab0692d6a11db556c81f7008789af5ef181d6fd0e7a9afba83c3",
"tools/rank038.cpp":"b6c8cc56143d60c053834f6f5ffb0f5fc778a16120ed08a8540bfd79feee4585"}
SIG=["d380c645b149eab2ab17224cba73ad9c3d71d8d4c9f545a67445ec56c6780665",
     "8fc6943874041edf1ceff6bc15b9ae177bfc93f60cce7489bc2f7708725b4b6e",
     "2061101529b9f055210f4192ab142a40b19a494e4df8f48fae4722ebeccc71fa"]
REF=[.23526336835289655,.0005698544600154315]

def check(ok,msg):
    if not ok:
        raise ValueError(msg)

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def encode(data):
    return (json.dumps(data,sort_keys=True,allow_nan=False,indent=2)+"\n").encode()

def seal(data):
    return hashlib.sha256(encode(data)).hexdigest()

def confirm(path,data):
    raw=encode(data)
    if not path.exists():
        temp=path.with_suffix(".tmp")
        temp.write_bytes(raw)
        temp.replace(path)
    check(path.read_bytes()==raw,"changed "+path.name)

def read(name):
    return json.loads((OUT/(name+".json")).read_bytes())

def arrayhash(*arrays):
    h=hashlib.sha256()
    for x in arrays:
        h.update(np.asarray(x,dtype="<i8").tobytes())
    return h.hexdigest()

def selection(ref,rows,seeds):
    m,r=len(rows),len(seeds)
    check((m,r) in CFG and len(ref)==20 and len(set(ref))==20 and min(ref)>=0 and max(ref)<40,"split")
    check(len(set(rows))==m and min(rows)>=0 and max(rows)<300 and min(seeds)>=0 and max(seeds)<40,"rows")
    mask=np.zeros((40,300),bool)
    mask[np.ix_(seeds,rows)]=True
    check(mask.sum()==m*r and not mask[ref].any() and (mask.sum(0)==r).sum()==m,"physical")
    return mask

def plans():
    from _heldout import split
    check(list(signatures42())==SIG,"appendix A")
    for m,r in CFG:
        for b,h,x,y in replay42(m,r):
            check(np.array_equal(h,split(40,b,20)[0]),"replay half")
            selection(h,x,y)
    hashes=[]
    for b in range(512):
        h,x,y,q=paired42(b)
        check(np.array_equal(h,split(40,420000+b,20)[0]),"paired half")
        check(q.min()>=0 and q.max()<2000 and (np.diff(np.sort(q),axis=1)>0).all(),"groups")
        a=[selection(h,x[:m],y[:r]) for m,r in CFG]
        for i,(m,r) in enumerate(CFG):
            for j,(p,s) in enumerate(CFG):
                check((a[i]&a[j]).sum()==min(m,p)*min(r,s),"prefix")
        check(np.logical_or.reduce(a).sum()==600,"union")
        hashes.append(arrayhash(b,h,x,y,q))
    return [seal(hashes[i:i+16]) for i in range(0,512,16)]

def versions():
    def git(*args):
        return subprocess.check_output(["git","-C",SRC,*args],env=dict(os.environ,GIT_NO_LAZY_FETCH="1"))
    check(git("rev-parse","HEAD").decode().strip()==CODE and not git("status","--porcelain"),"vendor")
    manifest=json.loads((SRC/"banks-manifest.json").read_bytes())
    check(manifest["url"].endswith(DATA),"data revision")
    for p,h in PINS.items():
        check(digest(ROOT/p)==h,p)
        if p.endswith(".npz"):
            check(manifest["banks"]["cifar10"][Path(p).name]==h,"manifest")
    sources=["banks-manifest.json","paper/plotdata/rmse_heldout.json","paper/_heldout.py",
             "paper/_rmse_corrected.py","paper/_rmse_heldout.py","paper/_harness.py",
             "src/corrected_lds/estimator.py","src/corrected_lds/rank_debias.py"]
    j=json.loads((SRC/sources[1]).read_bytes())
    check([j["reference"][k] for k in ("mean","sd")]==REF,"published reference")
    known={(z["m"],s["R"]):tuple(z[n] for n in ("rmse","bias","sd")) for s in j["series"]
           if s["kind"]=="corrected" for z in s["rows"] if (z["m"],s["R"]) in CFG}
    check(known==OLD,"published anchors")
    return dict(code=CODE,data=DATA,files={p:digest(SRC/p) for p in sources},stamp=j["banks"]["cifar10"])

def scripts():
    return {p.name:digest(p) for p in (ROOT/"tools").glob("*042.py")}

def frozen(create=False):
    check(__debug__ and np.__version__=="2.3.5","python/numpy")
    env=dict(python=platform.python_version(),system=platform.system(),numpy=np.__version__,scipy=scipy.__version__,
             device="CPU",threads=[os.getenv(k) for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")])
    check(env["threads"]==["1"]*3,"thread settings")
    build=read("build")
    check(build["dll"]==digest(OUT/"rank042.dll") and build["src"]==PINS["tools/rank038.cpp"],"build")
    tests=read("tests")
    check(tests["scripts"]==scripts() and tests["passed"] and tests["build"]==build,"tests")
    lock=dict(inputs=PINS,scripts=scripts(),vendor=versions(),build=build,environment=env,tests=tests,
        plans=SIG,blocks=plans(),predictions=[dict(m=m,k=k,pred=v) for (m,k),v in forecast().items()],
        anchors=[dict(m=m,r=r,values=list(OLD[m,r])) for m,r in CFG],reference=REF,
        budget=dict(train=0,download=0,attribution=0,paid=0,replay=200,new=512,configs=[list(t) for t in CFG],
                    reads=[100,150,400,600],union=600,reference=6000,groups=[64,1],k=[64,2000],chunk=16),
        scoring="EK-FAC mean of 30 before scoring, stacked, common replica columns, section 5 Orig/Plug. Hseed Orig only.",
        primary="section 6, only new m50 Orig. loss3-loss2; 3 sample MCSE. upper64<0 and lower2000>0 confirm; lower64>0 or upper2000<0 refute; else insufficient. failed verification incomplete.",
        secondary="m200 both upper<0. Vq+C, full bias squared+variance. J lower>0 and P3 upper<0. report P2. no grid extension. frozen D and D+48T/m.",
        tolerance=dict(replay=1e-8,ordinary=1e-11,moment_relative=1e-12,counts=0))
    if create:
        confirm(OUT/"lock.json",lock)
        confirm(OUT/"seal.json",dict(lock=seal(lock)))
    check(digest(OUT/"lock.json")==seal(lock)==read("seal")["lock"],"frozen")
    return lock

def inputs(lock):
    from corrected_lds import load_pool,load_pool_tda,predictions_tda
    from corrected_lds.banks.artifacts import subsets_digest
    from _harness import bank_stamp
    check(seal(lock)==read("seal")["lock"]==digest(OUT/"lock.json"),"pre-read")
    gate=OUT/"gate.json"
    if not gate.exists():
        confirm(gate,dict(lock=seal(lock),sealed_ns=(OUT/"seal.json").stat().st_mtime_ns,before_load_ns=time.time_ns()))
    g=read("gate")
    check(g["lock"]==seal(lock) and g["sealed_ns"]<=g["before_load_ns"],"read gate")
    pool=load_pool(BANK/"pool.npz")
    tda=load_pool_tda(BANK/"pool_tda_ekfac.npz")
    stamp=dict(dataset="cifar10",M=300,R=40,Q=2000,n=50000,alpha=.5,train_hash="0c79d6744e51f344",
               query_hash="72eeeba5111be6e3",code_version="corrected-lds-0.1.0")
    check(stamp==bank_stamp(pool)==lock["vendor"]["stamp"] and pool.seed_mode=="nested","stamp")
    check((tda.dataset,tda.method,tda.R_tda,tda.g.shape)==("cifar10","ekfac",30,(30,300,2000)),"ensemble")
    check(np.array_equal(pool.train_idx,tda.train_idx) and np.array_equal(pool.query_idx,tda.query_idx)
          and subsets_digest(pool.subsets)==tda.subsets_sha16,"binding")
    x=predictions_tda(pool,tda)
    y=pool.margins
    check(x.shape==(300,2000) and y.shape==(40,300,2000) and x.dtype==y.dtype==np.float64
          and np.isfinite(x).all() and np.isfinite(y).all() and np.array_equal(x,tda.g.mean(axis=0)),"arrays")
    confirm(OUT/"inputs.json",dict(gate=g,stamp=stamp,mean30=True,aligned=True,nested=True,subset=tda.subsets_sha16))
    x.setflags(write=False)
    y.setflags(write=False)
    return x,y

if __name__=="__main__":
    print("lock",seal(frozen(True)))
