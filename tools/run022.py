"""TRAK-10 单元 0。分片预测与主判定，无参考评分。"""
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import time

import numpy as np

from components020 import components
from components022 import half_components
from freeze022 import (KEYS, LOCK, NEW, OUT, POOL, ROOT, STAGES, TDA, WORKERS,
                       digest, frozen, require, save, split)
from metrics022 import primary
from run015 import seal
from run018 import checkpoint

SCALARS = OUT/"scalars"
COUNTS = "floor clip fallback invalid_q zero_g zero_v den_tiny den_nonpos z_nan z_inf valid".split()
FIELDS = "N K U rho theta F lambda t beta_m C A H amp_mean covariance clip_loss".split()+COUNTS+["reason"]
NOISE = "lambda t beta_m amp_mean floor zero_v den_tiny den_nonpos z_nan z_inf".split()


def load(lock):
    from _harness import bank_stamp
    from corrected_lds import load_pool, load_pool_tda, predictions_tda
    pool = load_pool(POOL)
    require(bank_stamp(pool)==lock["bank"] and pool.seed_mode=="nested"
            and pool.margins.shape==(40,300,2000) and pool.margins.dtype==np.float64
            and np.isfinite(pool.margins).all(),"bank")
    tda = load_pool_tda(TDA)
    g = predictions_tda(pool,tda,[0])
    unit = dict(method=tda.method,inner=tda.inner,features=tda.e_features,units=tda.R_tda,
                member=0,subset_sha16=tda.subsets_sha16,shape=list(g.shape))
    require(unit==lock["unit"] and unit["features"]==10 and g.shape==(300,2000) and g.dtype==np.float64
            and np.isfinite(g).all() and np.array_equal(g,tda.g[0]),"TRAK-10 unit")
    pool.margins.setflags(write=False)
    g = g.copy()
    g.setflags(write=False)
    return pool,g


def select(row,p,k,ma,g):
    panels,groups = split(row)
    m,i = panels[p],groups[k]
    require(len(i)==(20 if k=="J" else 5) and set(i)<=set(groups["J"]) and
            len(m)==(200 if p=="M" else 100),"panel")
    x,y = g[m],ma[np.ix_(i,m)]
    require(np.array_equal(x,g.take(m,axis=0)) and all(np.array_equal(y[j],ma[z].take(m,axis=0))
            for j,z in enumerate(i)),"order")
    return x,y


def columns(x,keys):
    return {k:(x[k] if k=="reason" else int(x[k]) if k in COUNTS else
               float(x[k]) if x[k] else None) for k in keys}


def old_tables():
    old,check = {},{}
    for tag in ("020","021"):
        with (ROOT/"reports"/tag/"repeat.csv").open(encoding="utf8",newline="") as f:
            for x in csv.DictReader(f):
                if tag=="021" and x["stage"]=="swap":
                    continue
                r = int(x["r"])
                require(int(x["m"])==200 and r in (5,20),"history")
                group = x["stage"] if tag=="021" else ("I" if r==5 else "J")
                key = int(x["stream"]),int(x["b"]),"M",group
                target = old if tag=="020" and x["method"]=="T" else check
                require(key not in target,"duplicate")
                target[key] = columns(x,FIELDS if target is old else NOISE)
    require(set(old)=={(s,b,"M",k) for s,b in KEYS for k in ("I","J")} and
            set(check)=={(s,b,p,k) for s,b in KEYS for p,k in STAGES if p=="M"},"old keys")
    return old,check


def confirm(name,data,create):
    path = OUT/(name+".json")
    if create and not path.exists():
        save(path,data)
    require(json.loads(path.read_bytes())==data,name+" drift")


def collect(plans,create=False):
    items,source = old_tables()
    binding = digest(LOCK)
    audit = {}
    records = []
    for p,k in NEW:
        stage = p+"_"+k
        audit[stage] = {}
        for a,b in KEYS:
            z = checkpoint(SCALARS,binding,plans[a][b],stage)
            x = z["values"]
            require(set(x)==set(FIELDS),"schema")
            items[a,b,p,k] = x
            records.append(x)
            for key,v in z["audit"].items():
                audit[stage][key] = max(audit[stage].get(key,0.),v)
    require(len(items)==6000 and len(records)==len(list(SCALARS.glob("*.json")))==5200,"budget")
    for key,x in source.items():
        require(all(items[key][name]==x[name] for name in NOISE),"shared noise")
    receipt = dict(binding=binding,new=len(records),total=len(items),noise_pairs=len(source),
                   max_abs=audit,values_sha256=seal(records))
    confirm("predictions",receipt,create)
    result,leaves = primary(items)
    confirm("leave_one",leaves,create)
    gate = dict(primary=result,receipt_sha256=seal(receipt),leave_sha256=seal(leaves))
    confirm("decision",gate,create)
    return items,receipt,leaves,gate


def run():
    lock,plans = frozen()
    import _heldout
    import _rmse_corrected as base
    old_tables()
    SCALARS.mkdir(exist_ok=True)
    binding = digest(LOCK)
    todo = {}
    for p,k in NEW:
        stage = p+"_"+k
        todo[stage] = []
        for a,b in KEYS:
            if (SCALARS/f"{stage}_{a}_{b}.json").exists():
                checkpoint(SCALARS,binding,plans[a][b],stage)
            else:
                todo[stage].append((p,k,a,b))
    pool,g = load(lock)
    print("TRAK-10 verified",flush=True)
    path = OUT/"times.json"
    times = json.loads(path.read_bytes()) if path.exists() else {}

    def job(params):
        p,k,a,b = params
        row = plans[a][b]
        def compute():
            x,y = select(row,p,k,pool.margins,g)
            func = components if p=="M" else half_components
            z = func(base,x,y,deep=b in (0,199))
            z["values"] = {key:z["values"][key] for key in FIELDS}
            return z
        checkpoint(SCALARS,binding,row,p+"_"+k,compute)

    with _heldout.seed_noise(pool), ThreadPoolExecutor(max_workers=WORKERS) as workers:
        require(base.CLIP==2 and base.seed_noise_variance_stacked.__name__=="seed_noise_variance_stacked",
                "noise")
        for stage,missing in todo.items():
            if missing:
                wall,cpu = time.perf_counter(),time.process_time()
                for i,_ in enumerate(workers.map(job,missing),1):
                    if i%100==0:
                        print(stage,i,flush=True)
                times.setdefault(stage,[]).append(dict(count=len(missing),seconds=time.perf_counter()-wall,
                                                       cpu_seconds=time.process_time()-cpu))
                save(path,times)
    _,_,_,gate = collect(plans,True)
    print("sealed",gate,flush=True)


if __name__=="__main__":
    run()
