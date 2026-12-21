"""040 事前锁和 16 次断点。旧块只读。"""
import csv
import time
import sys
import subprocess
import json
from pathlib import Path
import numpy as np
from source040 import (OUT,ROOT,PUB,B,CHUNK,Q,J,Ks,SIZE,LOCK,CHECKS,REFS,HASHES,PINS,
                       digest,seal,check,read,confirm,verify,old)

TASK="7ca002fc00322048a3d65bba74eb531349967549e6722b9e3c65a0af5bb80561"
MODULES="appendix source rank panel freeze predict pair metrics test_shared".split()
AXES=("Orig2","Ratio2","Plug2","P992","Orig3","Ratio3","Plug3","P993")
CONTRASTS=((4,0),(5,1),(6,2),(7,3),(1,0),(2,0),(1,2),(1,3),(5,4),(6,4),(5,6),(5,7))
MOVES=(0,8,10)
SWITCH=((1,0),(2,0),(1,2))


def scripts():
    return {n+"040.py":digest(ROOT/"tools"/(n+"040.py")) for n in MODULES}


def slopes():
    with (PUB/"forecast.csv").open() as fp:
        table={f"{t['bank']}_{t['attr']}_{t['m']}":float(t["A"]) for t in csv.DictReader(fp) if t["score"]=="Orig"}
    check(len(table)==8,"slopes")
    return table


def frozen(create=False):
    verify()
    path=ROOT/"reports/040/TASK.md"
    check(digest(path if path.exists() else ROOT/"CODEX_NEXT.md")==TASK,"task")
    test=read("tests")
    check(test["scripts"]==scripts() and test["passed"] and test["history"]==digest(OUT/"history.txt"),"tests")
    build=read("build")
    check(build["dll"]==digest(OUT/"rank040.dll") and build["src"]==PINS["tools/rank038.cpp"]
          and build["threads"]<=6 and build==test["build"],"kernel")
    manifest=dict(task=TASK,pins=PINS,archived_link=digest(PUB/"REPORT.md"),prior=HASHES,
        scripts=scripts(),dependencies=LOCK["dependencies"],vendor=LOCK["vendor"],code=LOCK["code"],
        data=LOCK["data"],environment=LOCK["environment"],build=build,source=seal(read("source")),
        tests=seal(test),refs=list(REFS),axes=list(AXES),slopes=slopes(),
        contrasts=[list(p) for p in CONTRASTS],moves=list(MOVES),switches=[list(p) for p in SWITCH],
        budget=dict(B=B,J=J,Q=Q,Ks=list(Ks),chunk=CHUNK,reads=[64,96,128,192],union=192,
                    new_reference_panels=2048,training=0,attribution=0,downloads=0,paid=0),
        plan="039 masks ix and query prefixes. H0 all, Hout sorted mask[64:], Hrand sorted remaining after independent delete 64 with 40,R,b,0. ix[5:] ascending. match groups, no reroll",
        stages="old audit, lock, Q derivatives and conditional forecasts sealed before any k<Q new loss. group reference scores stored unevaluated. pair, seal, export twice",
        decision="only Hout cifar10 P 64 Orig. d=mean_u,j of paired 3-2 squared losses. sample sd over b / sqrt(512), 3 MCSE. upper64<0 and lower2000>0 confirm, lower64>0 or upper2000<0 refute, else insufficient, critical missing incomplete",
        stats="5.2 switches using population covariance of all b,u,j. J/(J-1) corrected Vq except Q. C=mse-Vq. 5.3 all comparisons. leave synchronous blocks/units. no alternate gates",
        prediction="appendix C Orig aligned. T=1/k-1/Q. total D+T*[0,A039,As,Av,Av+Ac], Vq T*[0,A039,As,Av], C D+T*[0,Ac]. paired obs-pred. seven point MAE",
        failure="no exclusion. curve incomplete if any derivative boundary. preserve failures. 1e-11 ordinary, raw moments +1e-12 max abs scale, exact counts")
    if create:
        confirm(OUT/"lock.json",manifest)
        confirm(OUT/"lock.sha256.json",dict(sha256=seal(manifest)))
    check(digest(OUT/"lock.json")==read("lock.sha256")["sha256"]==seal(manifest),"lock")
    return manifest


def checkpoint(folder,name,key,worker=None):
    fp=folder/(name+".npz")
    path=folder/(name+".json")
    if not path.exists():
        check(worker is not None,"missing "+name)
        arrays,checks=worker()
        tmp=fp.with_suffix(".tmp")
        with tmp.open("wb") as out:
            np.savez(out,**arrays)
        tmp.replace(fp)
        data=dict(key=key,sha256=digest(fp),checks=checks,shape={k:list(a.shape) for k,a in arrays.items()})
        confirm(path,dict(data=data,receipt=seal(data)))
    doc=json.loads(path.read_bytes())
    data=doc["data"]
    check(seal(data)==doc["receipt"] and data["key"]==key and digest(fp)==data["sha256"],"block drift")
    with np.load(fp,allow_pickle=False) as z:
        arrays={k:z[k] for k in z.files}
    check(data["shape"]=={k:list(a.shape) for k,a in arrays.items()} and
          all(a.dtype==np.float64 and np.isfinite(a).all() for a in arrays.values()),"invalid arrays")
    return arrays,data["checks"],doc["receipt"]


def chunk(stage,bank,i,plan,prior,worker=None):
    physical,new,_,_=plan
    key=dict(lock=read("lock.sha256")["sha256"],stage=stage,bank=bank,b=i,
             physical=old.sha(physical[i:i+CHUNK]),rows=old.sha(new[i:i+CHUNK]),
             old=[CHECKS[p]["done"][bank]["blocks"][i//CHUNK] for p in ("candidate","reference")],
             prefix=seal([old.sha(old.queries(SIZE[bank][0],j)) for j in range(i,i+CHUNK)]),prior=prior)
    return checkpoint(OUT,f"{stage}_{bank}_{i:04d}",key,worker)


def phase(stage,bank_job):
    from source040 import plan
    lock=frozen()
    prior=lock["source"] if stage=="predict" else receipt("predict")["sha256"]
    times={}
    blocks={}
    for bank in SIZE:
        t,c=time.perf_counter(),time.process_time()
        p=plan(bank)
        timer=f"{stage}_{bank}_time"
        try:
            run=bank_job(bank,p,lock)
            hashes=[]
            for i in range(0,B,CHUNK):
                _,_,h=chunk(stage,bank,i,p,prior,lambda:run(i))
                hashes.append(h)
                if (i+CHUNK)%64==0:
                    print(stage,bank,i+CHUNK,flush=True)
            del run
            check(hashes==[chunk(stage,bank,i,p,prior)[2] for i in range(0,B,CHUNK)],"phase reread")
            blocks[bank]=hashes
        except Exception as exc:
            confirm(OUT/f"failure_{stage}_{bank}_{time.time_ns()}.json",
                    dict(error=type(exc).__name__,stage=stage,bank=bank,start=locals().get("i")))
            raise
        if not (OUT/(timer+".json")).exists():
            confirm(OUT/(timer+".json"),dict(seconds=time.perf_counter()-t,cpu=time.process_time()-c))
        times[bank]=read(timer)
    doc=dict(stage=stage,prior=prior,lock=seal(lock),blocks=blocks,times=times)
    confirm(OUT/(stage+".json"),dict(doc=doc,sha256=seal(doc)))
    print(stage,receipt(stage)["sha256"])


def receipt(stage):
    r=read(stage)
    check(r["sha256"]==seal(r["doc"]) and r["doc"]["lock"]==read("lock.sha256")["sha256"]
          and r["doc"]["stage"]==stage and all(len(r["doc"]["blocks"][b])==B//CHUNK for b in SIZE),"phase")
    return r


if __name__=="__main__":
    print(seal(frozen(True)))
