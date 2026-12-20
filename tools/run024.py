"""024 仅读已有 QNLI 输入。"""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

from components020 import components
from components024 import full_components
from freeze024 import BANK, FILES, LOCK, OUT, WORKERS, digest, frozen, require, save, seal, verify
from metrics024 import stats
from run018 import checkpoint
from run022 import FIELDS

SCALARS = OUT/"scalars"


def confirm(name,data,create=False):
    path = OUT/(name+".json")
    if create and not path.exists():
        save(path,data)
    require(json.loads(path.read_bytes())==data,name+" mismatch")


def validate(pool,tda,g,expected,stamp):
    require(stamp==expected and pool.seed_mode=="nested" and pool.n==50000 and pool.alpha==.5
            and pool.margins.shape==(20,400,2000) and pool.margins.dtype==np.float64
            and np.isfinite(pool.margins).all(),"QNLI bank")
    require(tda.dataset==pool.dataset=="qnli" and tda.e_features==5 and "trak" in tda.method.lower()
            and g.shape==(400,2000) and g.dtype==np.float64 and np.array_equal(g,tda.g[0])
            and np.isfinite(g).all() and np.array_equal(pool.train_idx,tda.train_idx)
            and np.array_equal(pool.query_idx,tda.query_idx),"TRAK-5 pairing")


def load(lock):
    from _harness import bank_stamp
    from corrected_lds import load_pool,load_pool_tda,predictions_tda
    from corrected_lds.banks.artifacts import subsets_digest
    f,t = BANK/"pool.npz",BANK/"pool_tda_trak5.npz"
    for path in (f,t):
        verify(path,FILES[path.name])
    pool,tda = load_pool(f),load_pool_tda(t)
    g = predictions_tda(pool,tda,[0])
    stamp = bank_stamp(pool)
    validate(pool,tda,g,lock["bank"],stamp)
    require(subsets_digest(pool.subsets)==tda.subsets_sha16,"subset pairing")
    record = dict(lock=digest(LOCK),files={x.name:digest(x) for x in (f,t)},bank=stamp,
                  loader=lock["source"],unit=0,method=tda.method,inner=tda.inner,features=tda.e_features,
                  units=tda.R_tda,seed_mode=pool.seed_mode,subset_sha16=tda.subsets_sha16,
                  output=list(pool.margins.shape),prediction=list(g.shape),dtype="float64",
                  finite=True,order_match=True)
    require(record["files"]==FILES,"inputs changed")
    confirm("inputs",record,True)
    pool.margins.setflags(write=False)
    g = g.copy()
    g.setflags(write=False)
    return pool,g,record


def select(job,ma,g):
    m,i = job["m"],job["g"]
    x,y = g[m],ma[np.ix_(i,m)]
    require(len(m) in (200,400) and len(i) in (5,20) and np.array_equal(x,g.take(m,axis=0)) and
            all(np.array_equal(y[j],ma[z].take(m,axis=0)) for j,z in enumerate(i)),"order")
    return x,y


def evaluate(job,ma,g,base):
    x,y = select(job,ma,g)
    require(len(x)==(400 if job["key"][1]=="M" else 200),"dispatch")
    func = components if len(x)==200 else full_components
    z = func(base,x,y,deep=job["deep"])
    z["values"] = {k:z["values"][k] for k in FIELDS}
    return z


def checkpoint_key(uid,job):
    b,p,k = job["key"]
    return np.r_[0,b,len(job["m"]),len(job["g"]),int(job["deep"]),job["m"],job["g"]],f"{uid}_{p}_{k}"


def assemble(lookup,jobs,records):
    require(len(records)==len(jobs) and len(lookup)==3000,"coverage")
    values,errors = [],{}
    for job,z in zip(jobs,records,strict=True):
        v = z["values"]
        require(set(v)==set(FIELDS) and (not job["deep"] or {"rank","tau"}<=z["audit"].keys()),"schema")
        values.append(v)
        for k,x in z["audit"].items():
            errors[k] = max(errors.get(k,0.),x)
    items = {key:dict(values[uid]) for key,uid in lookup.items()}
    gate,tables = stats(items)
    rows = []
    for (b,panel,k),uid in lookup.items():
        job = jobs[uid]
        row = items[b,panel,k]
        rows.append(dict(b=b,panel=panel,group=k,m=len(job["m"]),r=len(job["g"]),
            slice_id=uid,multiplicity=job["uses"],**{v:row[v] for v in (*FIELDS,"W","C_fixed")}))
    tables["repeat"] = rows
    record = dict(gate=gate,max_abs=errors,values_sha256=seal(values),rows_sha256=seal(rows),
                  leave_sha256=seal(tables["leave_one"]))
    return record,tables


def collect(lock,lookup,jobs,inputs,create=False):
    require(inputs["lock"]==digest(LOCK) and inputs["files"]==lock["inputs"],"receipt")
    records = [checkpoint(SCALARS,seal(inputs),*checkpoint_key(uid,job)) for uid,job in enumerate(jobs)]
    require(len(list(SCALARS.glob("*.json")))==len(jobs),"budget")
    record,tables = assemble(lookup,jobs,records)
    record["inputs_sha256"] = seal(inputs)
    confirm("decision",record,create)
    return record,tables


def run():
    lock,lookup,jobs = frozen()
    import _heldout
    import _rmse_corrected as base
    pool,g,inputs = load(lock)
    print("inputs verified",inputs,flush=True)
    SCALARS.mkdir(exist_ok=True)
    binding = seal(inputs)
    todo = {}
    for uid,job in enumerate(jobs):
        row,name = checkpoint_key(uid,job)
        if (SCALARS/f"{name}_{row[0]}_{row[1]}.json").exists():
            checkpoint(SCALARS,binding,row,name)
        else:
            _,p,_ = job["key"]
            todo.setdefault(p,[]).append(uid)
    path = OUT/"times.json"
    times = json.loads(path.read_bytes()) if path.exists() else {}

    def compute(uid):
        job = jobs[uid]
        checkpoint(SCALARS,binding,*checkpoint_key(uid,job),lambda:evaluate(job,pool.margins,g,base))

    with _heldout.seed_noise(pool), ThreadPoolExecutor(max_workers=WORKERS) as workers:
        require(base.CLIP==2 and base.seed_noise_variance_stacked.__name__=="seed_noise_variance_stacked",
                "noise")
        for stage,batch in todo.items():
            wall,cpu = time.perf_counter(),time.process_time()
            for i,_ in enumerate(workers.map(compute,batch),1):
                if i%100==0:
                    print(stage,i,flush=True)
            times.setdefault(stage,[]).append(dict(count=len(batch),seconds=time.perf_counter()-wall,
                                                   cpu_seconds=time.process_time()-cpu))
            save(path,times)
    result,_ = collect(lock,lookup,jobs,inputs,True)
    print("sealed",result["gate"]["summary"])


if __name__=="__main__":
    run()
