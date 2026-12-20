"""026 仅生成五种预测及其核验摘要。此模块无真值、分组、误差输入。"""
import json
import math
import sys
import time

import numpy as np

from freeze026 import (BANKS,CHUNK,FILES,M,METHODS,OUT,Q,R,ROOT,check,confirm,digest,
                       frozen,save,seal,sha)
from score025 import score


def validate(bank,pool,tda,x,subset,stamp,expected):
    features = 10 if bank=="cifar10" else 5
    shape = (40,300,Q) if bank=="cifar10" else (20,400,Q)
    check(stamp==expected and pool.dataset==tda.dataset==bank and pool.seed_mode=="nested"
          and pool.margins.shape==shape and pool.n==50000 and pool.alpha==.5,"bank")
    check(tda.e_features==features and "trak" in tda.method.lower() and
          x.shape==shape[1:] and np.array_equal(x,tda.g[0]),"unit")
    check(pool.margins.dtype==x.dtype==np.float64 and np.isfinite(x).all() and
          np.isfinite(pool.margins).all(),"dtype or finite")
    check(np.array_equal(pool.train_idx,tda.train_idx) and np.array_equal(pool.query_idx,tda.query_idx)
          and subset==tda.subsets_sha16,"pairing")


def load(bank,lock):
    from _harness import bank_stamp
    from corrected_lds import load_pool,load_pool_tda,predictions_tda
    from corrected_lds.banks.artifacts import subsets_digest
    paths = []
    for name,pin in FILES[bank].items():
        p = ROOT/"runs"/name
        check(p.exists() and digest(p)==pin,"missing or conflicting "+p.name)
        paths.append(p)
    pool,tda = load_pool(paths[0]),load_pool_tda(paths[1])
    x = predictions_tda(pool,tda,[0])
    stamp,sub = bank_stamp(pool),subsets_digest(pool.subsets)
    validate(bank,pool,tda,x,sub,stamp,lock["stamps"][bank])
    receipt = dict(lock=seal(lock),bank=bank,stamp=stamp,files=FILES[bank],unit=0,method=tda.method,
                   features=tda.e_features,seed_mode=pool.seed_mode,subset_sha16=sub,
                   dtype="float64",shape=list(pool.margins.shape),finite=True,matched=True)
    confirm(OUT/bank/"inputs.json",receipt)
    return x.copy(),pool.margins,receipt


def select(x,y,row,m):
    a,u = row[1:m+1],row[m+1:].reshape(m,R)
    check(row.dtype==np.int64 and len(row)==1+m*(R+1) and a.min()>=0 and a.max()<len(x)
          and u.min()>=0 and u.max()<len(y),"indices")
    return x[a,:],y[u,a[:,None],:]


def direct(x,y,stats,values):
    m,q = x.shape
    worst = 0.
    for j in range(q):
        a = x[:,j]
        z = y[:,:,j].sum(axis=1)/5
        ac,zc = a-math.fsum(a)/m,z-math.fsum(z)/m
        A,B,V = ac@ac/(m-1),ac@zc/(m-1),zc@zc/(m-1)
        H = np.sum((y[:,:,j]-z[:,None])**2)/(4*m)
        D = max(V-H/5,V/4)
        T = min(1.,max(-1.,B/math.sqrt(A*D)))
        t = H/(5*D)
        beta = t*(2+3*t)/(4*(m-1))+3*t*t/(16*m)
        F = T*(1+(1-T*T)/(2*(m-1)))
        scores = [T,F,T/(1+beta),T*(m-2)/(m-1),F/(1+beta)]
        for u,v in zip([A,B,V,H,*np.clip(scores,-1,1)],(*stats,*values),strict=True):
            worst = max(worst,abs(float(u-v[j]))/max(1.,abs(float(u))))
    check(worst<=1e-11,"column audit")
    return worst


def one(x,y,row,m,deep):
    xb,yb = select(x,y,row,m)
    check(xb.shape==(m,x.shape[1]) and yb.shape==(m,R,x.shape[1]),"sample")
    z = yb.mean(1)
    stats = (xb.var(0,ddof=1),((xb-xb.mean(0))*(z-z.mean(0))).sum(0)/(m-1),
             z.var(0,ddof=1),yb.var(1,ddof=1).mean(0))
    out,clips,floor,nonpositive = score(*stats,m,R)
    values = np.stack([out[k] for k in METHODS])
    check(np.isfinite(values).all(),"nonfinite score")
    err = direct(xb,yb,stats,values) if deep else None
    u = row[m+1:].reshape(m,R)
    meta = dict(b=int(row[0]),distinct=int(len(np.unique(row[1:m+1]))),
        repeated=int((np.diff(np.sort(u,axis=1),axis=1)==0).any(1).sum()),
        floor=floor,nonpositive=nonpositive,clip=clips,means=values.mean(1).tolist(),audit=err)
    return values,meta


def checkpoint(folder,receipt,rows,total,x=None,y=None,m=M):
    start = int(rows[0,0])
    path = folder/f"pred_{start:04d}.npy"
    meta = path.with_suffix(".json")
    binding = [seal(receipt),sha(rows),m,total]
    if not meta.exists():
        check(x is not None and not path.exists(),"missing or partial predictions")
        first = time.perf_counter()
        values,items = zip(*(one(x,y,row,m,int(row[0]) in (0,total-1)) for row in rows))
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.save(f,np.stack(values),allow_pickle=False)
        tmp.replace(path)
        data = dict(binding=binding,items=list(items),digest=digest(path),seconds=time.perf_counter()-first)
        save(meta,dict(data=data,sha256=seal(data)))
    obj = json.loads(meta.read_bytes())
    data = obj["data"]
    check(seal(data)==obj["sha256"] and data["binding"]==binding and digest(path)==data["digest"],"binding")
    v = np.load(path,allow_pickle=False)
    items = data["items"]
    check(v.shape==(len(rows),len(METHODS),receipt["shape"][-1]) and v.dtype==np.float64
          and np.isfinite(v).all() and (abs(v)<=1).all() and
          np.array_equal(v.mean(2),[z["means"] for z in items]),"reread")
    check([z["b"] for z in items]==rows[:,0].tolist() and all((z["audit"] is not None)==
          (z["b"] in (0,total-1)) for z in items),"coverage")
    return v,items,obj["sha256"],data["seconds"]


def collect(folder,receipt,plan,chunk=CHUNK,m=M):
    parts = [checkpoint(folder,receipt,plan[b:b+chunk],len(plan),m=m) for b in range(0,len(plan),chunk)]
    check(len(list(folder.glob("pred_*.npy")))==len(parts),"extra")
    end = dict(inputs=seal(receipt),chunks=seal([p[2] for p in parts]),seconds=sum(p[3] for p in parts))
    return np.concatenate([v[0] for v in parts]),[i for v in parts for i in v[1]],end


def run_bank(bank,lock,plan):
    folder = OUT/bank
    folder.mkdir(exist_ok=True)
    x,y,receipt = load(bank,lock)
    for b in range(0,len(plan),CHUNK):
        checkpoint(folder,receipt,plan[b:b+CHUNK],len(plan),x,y)
        if (b+CHUNK)%256==0:
            print(bank,b+CHUNK,flush=True)
    del x,y
    _,_,end = collect(folder,receipt,plan)
    confirm(folder/"sealed.json",end)
    print(bank,end,flush=True)


if __name__=="__main__":
    lock,plans = frozen()
    for name in BANKS:
        try:
            run_bank(name,lock,plans[name])
        except (ValueError,OSError,FloatingPointError) as exc:
            print(name,"incomplete",type(exc).__name__,str(exc),file=sys.stderr)
            confirm(OUT/name/"failure.json",dict(stage="prediction",reason=type(exc).__name__))
