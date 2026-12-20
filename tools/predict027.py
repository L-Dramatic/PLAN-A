"""每个 b 共用一次两级选择。无目标、跨 b 调整或跨方法调分。"""
import json
import math
import time
import tracemalloc

import numpy as np

from freeze027 import (ATTR,CHUNK,FILES,M,METHODS,OUT,Q,R,ROOT,check,confirm,digest,
                       frozen,save,seal,sha)
from score025 import score

UNITS = dict(S=("source_L3","single-trajectory",1,30),E=("ekfac","single-member",1,30),
             P=("trak10","separated-avg-eq15",10,50))


def validate(i,pool,tda,x,sub):
    check(tda.dataset==pool.dataset=="cifar10" and
          (tda.method,tda.inner,tda.e_features,tda.R_tda)==UNITS[i],"unit")
    check(np.array_equal(pool.train_idx,tda.train_idx) and np.array_equal(pool.query_idx,tda.query_idx)
          and sub==tda.subsets_sha16,"pairing")
    check(x.shape==(tda.M,tda.Q)==(300,Q) and np.array_equal(x,tda.g[0])
          and tda.g.dtype==x.dtype==np.float64 and np.isfinite(x).all(),"predictions")


def load(lock):
    from _harness import bank_stamp
    from corrected_lds import load_pool,load_pool_tda,predictions_tda
    from corrected_lds.banks.artifacts import subsets_digest

    def path(p):
        f = ROOT/"runs"/p
        check(f.is_file() and digest(f)==FILES[p],"input "+f.name)
        return f

    yfile,*files = FILES
    pool = load_pool(path(yfile))
    y = pool.margins
    stamp = bank_stamp(pool)
    sub = subsets_digest(pool.subsets)
    check(stamp==lock["stamps"]["cifar10"] and pool.seed_mode=="nested"
          and y.shape==(40,300,Q) and y.dtype==np.float64 and np.isfinite(y).all(),"bank")
    y.setflags(write=False)
    xs,units,failed = {},{},{}
    for i,p in zip(ATTR,files,strict=True):
        try:
            tda = load_pool_tda(path(p))
            x = predictions_tda(pool,tda,[0])
            validate(i,pool,tda,x,sub)
            xs[i] = x.copy()
            xs[i].setflags(write=False)
            units[i] = list(UNITS[i])
            del tda,x
        except (OSError,ValueError,AssertionError) as e:
            print(i,"incomplete",e)
            failed[i] = type(e).__name__
    receipt = dict(lock=seal(lock),files=FILES,units=units,member=0,stamp=stamp,
                   subset_sha16=sub,matched=True,finite=True,dtype="float64",seed_mode="nested",
                   shape=list(y.shape),available=list(xs),failed=failed)
    confirm(OUT/"inputs.json",receipt)
    return xs,y,receipt


def select(xs,y,row,m):
    a,u = row[1:m+1],row[m+1:].reshape(m,R)
    check(row.dtype==np.int64 and len(row)==1+m*(R+1) and a.min()>=0 and a.max()<y.shape[1]
          and u.min()>=0 and u.max()<len(y),"indices")
    return {i:x[a] for i,x in xs.items()},y[u,a[:,None],:]


def jack(dx,dy,h,A,B,V,H,T):
    m = len(dx)
    scale = m/(m-1)
    def drop(c,d,e):
        return ((m-1)*c-scale*d*e)/(m-2)
    a,v,c = drop(A,dx,dx),drop(V,dy,dy),drop(B,dx,dy)
    left = (m*H-h)/(m-1)
    check((a>0).all() and (v>0).all() and (left>=0).all(),"undefined deletion")
    d = v-left/R
    before = c/np.sqrt(a*np.maximum(d,v/4))
    check(np.isfinite(before).all(),"nonfinite deletion")
    base = before.clip(-1,1)
    raw = m*T-(m-1)*base.mean(axis=0)
    excess = np.maximum(abs(raw)-1,0)
    counters = dict(drop_n=base.size,drop_floor=int((d<v/4).sum()),drop_nonpos=int((d<=0).sum()),
                    drop_clip=int((abs(before)>1).sum()),raw_mean=float(raw.mean()),
                    excess_sum=float(excess.sum()),excess_max=float(excess.max()))
    return raw.clip(-1,1),raw,base,counters


def audit(x,yb,values,base,raw):
    # 独立按列、直接去行，使用点积与显式中心化
    m,q = x.shape
    def plain(a,rep):
        n = len(a)
        y = rep.sum(axis=1)/5
        u,v = a-math.fsum(a)/n,y-math.fsum(y)/n
        A,B,V = u@u/(n-1),u@v/(n-1),v@v/(n-1)
        H = np.sum((rep-y[:,None])**2)/(4*n)
        D = max(V-H/5,V/4)
        T = min(1.,max(-1.,B/math.sqrt(A*D)))
        t = H/(5*D)
        beta = t*(2+3*t)/(4*(n-1))+3*t*t/(16*n)
        F = T*(1+(1-T*T)/(2*(n-1)))
        return np.clip([T,F,T/(1+beta),T*(n-2)/(n-1),F/(1+beta)],-1,1)
    scores = np.array([plain(x[:,k],yb[:,:,k]) for k in range(q)]).T
    err = dict(original=float(abs(scores-values[[0,1,2,3,5]]).max()),drop=0.,raw=0.,clipped=0.)
    for k in ((0,1,17,1999) if q==Q else range(q)):
        direct = np.array([plain(np.delete(x[:,k],j),np.delete(yb[:,:,k],j,axis=0))[0]
                           for j in range(m)])
        ref = m*scores[0,k]-(m-1)*math.fsum(direct)/m
        err["drop"] = max(err["drop"],float(abs(direct-base[:,k]).max()))
        err["raw"] = max(err["raw"],float(abs(ref-raw[k])))
        err["clipped"] = max(err["clipped"],float(abs(np.clip(ref,-1,1)-values[4,k])))
    check(max(err.values())<1e-10,"direct verification")
    return err


def timed(fn,profile,*args):
    if profile:
        tracemalloc.start()
    try:
        start = time.perf_counter_ns()
        out = fn(*args)
        elapsed = time.perf_counter_ns()-start
        return out,elapsed,tracemalloc.get_traced_memory()[1] if profile else None
    finally:
        if profile:
            tracemalloc.stop()


def one(x,yb,y,h,b,deep):
    m = len(x)
    dx,dy = x-x.mean(0),y-y.mean(0)
    stats = ((dx*dx).sum(0)/(m-1),(dx*dy).sum(0)/(m-1),(dy*dy).sum(0)/(m-1),h.mean(0))
    (out,clips,floor,nonpos),ns,peak = timed(score,b==0,*stats,m,R)
    (out["T_JK"],raw,base,counts),jk_ns,jk_peak = timed(jack,b==0,dx,dy,h,*stats,out["T"])
    clips["T_JK"] = int((abs(raw)>1).sum())
    values = np.stack([out[k] for k in METHODS])
    check(np.isfinite(values).all(),"score")
    err = audit(x,yb,values,base,raw) if deep else None
    return values,dict(b=b,floor=floor,nonpos=nonpos,clip=clips,means=values.mean(1).tolist(),
                       audit=err,score_ns=ns,jk_ns=jk_ns,score_bytes=peak,jk_bytes=jk_peak,**counts)


def shared(xs,y,row,m,total):
    samples,yb = select(xs,y,row,m)
    b = int(row[0])
    z,h = yb.mean(1),yb.var(1,ddof=1)
    outputs = [one(x,yb,z,h,b,b in (0,total-1)) for x in samples.values()]
    return np.stack([v for v,_ in outputs]),{i:t[1] for i,t in zip(xs,outputs,strict=True)}


def checkpoint(folder,receipt,rows,total,x=None,y=None,m=M):
    start = int(rows[0,0])
    path = folder/f"pred_{start:04d}.npy"
    meta = path.with_suffix(".json")
    attrs = receipt["available"]
    binding = [seal(receipt),sha(rows),m,total,len(rows),len(attrs),len(METHODS),receipt["shape"][-1]]
    if not meta.exists():
        check(x is not None and not path.exists(),"missing or partial predictions")
        first = time.perf_counter()
        values,items = zip(*(shared(x,y,row,m,total) for row in rows))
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
    check(v.shape==tuple(binding[4:]) and v.dtype==np.float64 and np.isfinite(v).all()
          and (abs(v)<=1).all(),"reread")
    for j,i in enumerate(attrs):
        check(np.array_equal(v[:,j].mean(2),[z[i]["means"] for z in items]),"means")
        check([z[i]["b"] for z in items]==rows[:,0].tolist() and all((z[i]["audit"] is not None)==
              (z[i]["b"] in (0,total-1)) for z in items),"coverage")
    return v,items,obj["sha256"],data["seconds"]


def collect(folder,receipt,plan,chunk=CHUNK,m=M):
    parts = [checkpoint(folder,receipt,plan[b:b+chunk],len(plan),m=m) for b in range(0,len(plan),chunk)]
    check(len(list(folder.glob("pred_*.npy")))==len(parts),"extra")
    end = dict(inputs=seal(receipt),chunks=seal([p[2] for p in parts]),seconds=sum(p[3] for p in parts))
    return np.concatenate([v[0] for v in parts]),[i for v in parts for i in v[1]],end


def run(lock,plan):
    xs,y,receipt = load(lock)
    check(xs,"no inputs")
    for b in range(0,len(plan),CHUNK):
        checkpoint(OUT,receipt,plan[b:b+CHUNK],len(plan),xs,y)
        if (b+CHUNK)%256==0:
            print(b+CHUNK,flush=True)
    del xs,y
    _,_,end = collect(OUT,receipt,plan)
    confirm(OUT/"sealed.json",end)
    print(end,flush=True)


if __name__=="__main__":
    run(*frozen())
