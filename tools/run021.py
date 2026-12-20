"""先锁定交换主判定，再独立评分其余三块。"""
from concurrent.futures import ThreadPoolExecutor
import json
import time

import numpy as np

from components020 import components
from freeze021 import LOCK, OUT, POOL, TDA, WORKERS, digest, frozen, require, save, split
from metrics021 import FIELDS, KEYS, history, primary
from run015 import seal
from run018 import checkpoint

STAGES = ("swap","B1","B2","B3")
SCALARS = OUT/"scalars"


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
    require(unit==lock["unit"] and g.shape==(300,2000) and g.dtype==np.float64
            and np.isfinite(g).all() and np.array_equal(g,tda.g[0]),"SOURCE unit")
    pool.margins.setflags(write=False)
    g = g.copy()
    g.setflags(write=False)
    return pool,g


def select(row,stage,margins,g):
    m,groups = split(row)
    i = groups[stage]
    require(stage in STAGES and len(i)==5 and set(i)<set(groups["J"]) and
            not set(i)&set(row[2:22]),"group")
    x,y = g[m],margins[np.ix_(i,m)]
    require(np.array_equal(x,g.take(m,axis=0)) and all(np.array_equal(y[j],margins[s].take(m,axis=0))
            for j,s in enumerate(i)),"order")
    return x,y


def confirm(name,record,create):
    path = OUT/(name+".json")
    if create and not path.exists():
        save(path,record)
    require(json.loads(path.read_bytes())==record,name+" drift")


def collect(plans,stages,items):
    binding = digest(LOCK)
    receipt = {}
    for stage in stages:
        values,maximum = [],{}
        for a,b in KEYS:
            data = checkpoint(SCALARS,binding,plans[a][b],stage)
            x = data["values"]
            require(set(x)==set(FIELDS),"schema")
            items[a,b,stage] = x
            values.append(x)
            for k,v in data["audit"].items():
                maximum[k] = max(maximum.get(k,0.),v)
        receipt[stage] = dict(count=len(values),values_sha256=seal(values),max_abs=maximum)
    return receipt


def decision(plans,create=False):
    items,diag = history()
    receipt = collect(plans,("swap",),items)
    result,leaves = primary(items,diag)
    gate = dict(binding=digest(LOCK),swap=receipt["swap"],primary=result,leave_sha256=seal(leaves))
    confirm("decision",gate,create)
    return items,gate,leaves


def complete(plans,create=False):
    items,gate,leaves = decision(plans)
    receipt = collect(plans,STAGES[1:],items)
    require(len(list(SCALARS.glob("*.json")))==1600,"budget")
    record = dict(decision_sha256=digest(OUT/"decision.json"),blocks=receipt)
    confirm("verified",record,create)
    return items,gate,leaves,record


def run():
    lock,plans = frozen()
    import _heldout
    import _rmse_corrected as base
    SCALARS.mkdir(exist_ok=True)
    binding = digest(LOCK)
    prior = {}
    for stage in STAGES:
        prior[stage] = []
        for a,b in KEYS:
            if (SCALARS/f"{stage}_{a}_{b}.json").exists():
                checkpoint(SCALARS,binding,plans[a][b],stage)
            else:
                prior[stage].append((stage,a,b))
    if any(len(prior[k])<400 for k in STAGES[1:]):
        require((OUT/"decision.json").exists(),"blocks before decision")
    pool,g = load(lock)
    print("SOURCE verified",flush=True)
    path = OUT/"times.json"
    times = json.loads(path.read_bytes()) if path.exists() else {}

    def job(params):
        stage,a,b = params
        row = plans[a][b]
        def compute():
            x,y = select(row,stage,pool.margins,g)
            return components(base,x,y,deep=b in (0,199))
        checkpoint(SCALARS,binding,row,stage,compute)

    with _heldout.seed_noise(pool), ThreadPoolExecutor(max_workers=WORKERS) as workers:
        require(base.CLIP==2 and base.seed_noise_variance_stacked.__name__=="seed_noise_variance_stacked",
                "noise")
        for stage in STAGES:
            missing = prior[stage]
            if missing:
                wall,cpu = time.perf_counter(),time.process_time()
                for i,_ in enumerate(workers.map(job,missing),1):
                    if i%50==0:
                        print(stage,i,flush=True)
                times.setdefault(stage,[]).append(dict(count=len(missing),seconds=time.perf_counter()-wall,
                                                       cpu_seconds=time.process_time()-cpu))
                save(path,times)
            if stage=="swap":
                _,gate,_ = decision(plans,True)
                print("sealed",gate["primary"],flush=True)
    complete(plans,True)
    print("verified all")


if __name__=="__main__":
    run()
