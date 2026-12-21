"""032 一次处理 32 个编号，先封存评分，评测必须另行回读。"""
import json
import math
import time
import tracemalloc
import numpy as np
from freeze032 import (OUT,BANKS,CONFIG,B,CHUNK,check,confirm,digest,frozen,get_plan,inputs,
                       read,save,seal,sha)

ARMS = ("W","L","N")


def coefficient(r,R,arm):
    return 1/r-(1/R if arm=="N" else 0.)


def score(ax,bxy,v,h,r,c):
    check(r in (2,5) and 0<=c<=1/r and all(np.isfinite(x).all() and x.dtype==np.float64
          for x in (ax,bxy,v,h)) and (ax>0).all() and (v>0).all() and (h>=0).all(),"undefined")
    raw = v-c*h
    value = bxy/np.sqrt(ax*np.maximum(raw,v/4))
    check(np.isfinite(value).all(),"nonfinite")
    return value.clip(-1,1),dict(floor=int((raw<v/4).sum()),nonpos=int((raw<=0).sum()),
                                 clip=(abs(value)>1).sum(1).tolist())


def audit(x,y,c):
    m,r,q = y.shape
    out = np.empty(q)
    for k in range(q):
        z = y[:,:,k].sum(1)/r
        dx,dz = x[:,k]-math.fsum(x[:,k])/m,z-math.fsum(z)/m
        h = math.fsum(((y[:,:,k]-z[:,None])**2).ravel())/((r-1)*m)
        v = (dz@dz)/(m-1)
        out[k] = (dx@dz)/math.sqrt((dx@dx)*(m-1)*max(v-c*h,v/4))
    return out.clip(-1,1)


def counts(a,u):
    du = np.diff(np.sort(u,1),axis=1)==0
    D = sum(int((u[:,i]==u[:,j]).sum()) for i in range(u.shape[1]) for j in range(i))
    return dict(distinct=len(np.unique(a)),duplicate=int(du.sum()),repeated=int(du.any(1).sum()),D=D)


def one(xs,y,a,draws,deep):
    m,r = draws[0].shape
    check(a.shape==(m,) and a.min()>=0 and a.max()<y.shape[1],"positions")
    x = [v[a] for v in xs.values()]
    dx = [v-v.mean(0) for v in x]
    ax = np.stack([np.einsum("ij,ij->j",v,v) for v in dx])/(m-1)
    values,items = [],[]
    for arm,u in zip(ARMS,draws,strict=True):
        check(u.shape==(m,r) and u.min()>=0 and u.max()<len(y),"copies")
        obs = y[u,a[:,None]]
        z = obs.mean(1)
        centered = obs-z[:,None]
        h = np.einsum("ijk,ijk->k",centered,centered)/((r-1)*m)
        dz = z-z.mean(0)
        v = np.einsum("ij,ij->j",dz,dz)/(m-1)
        bxy = np.stack([np.einsum("ij,ij->j",w,dz) for w in dx])/(m-1)
        c = coefficient(r,len(y),arm)
        t,meta = score(ax,bxy,v,h,r,c)
        meta["audit"] = []
        if deep:
            meta["audit"] = [float(np.max(abs(audit(w,obs,c)-p))) for w,p in zip(x,t)]
            check(max(meta["audit"])<1e-11,"audit")
        values.append(t)
        items.append(dict(**meta,**counts(a,u)))
        check(arm!="N" or items[-1]["D"]==0,"N collision")
    return np.stack(values),items


def block(folder,binding,config,rows,total,xs=None,y=None):
    m,r = CONFIG[config]
    bank = binding["bank"]
    file = folder/f"pred_{bank}_{config}_{int(rows[0,0]):04d}.npy"
    meta = file.with_suffix(".json")
    shape = [len(rows),3,len(binding["attrs"]),binding["shape"][-1]]
    key = dict(binding=binding,config=config,shape=shape,total=total,slice=sha(rows),mr=[m,r])
    if not meta.exists():
        check(xs is not None and not file.exists() and list(xs)==binding["attrs"],"missing")
        start = time.perf_counter()
        items,values = [],[]
        offset = 251+(1500 if config=="B" else 0)
        for row in rows:
            b = int(row[0])
            draws = row[offset:offset+1500].reshape(3,m,r)
            score_array,info = one(xs,y,row[1:m+1],draws,b in (0,total-1))
            values.append(score_array)
            items.append(dict(b=b,arms=info))
        with file.open("xb") as f:
            np.save(f,np.stack(values),allow_pickle=False)
        data = dict(key=key,items=items,digest=digest(file),seconds=time.perf_counter()-start)
        save(meta,dict(data=data,sha256=seal(data)))
    obj = json.loads(meta.read_bytes())
    data = obj["data"]
    check(seal(data)==obj["sha256"] and data["key"]==key and digest(file)==data["digest"],"binding")
    v = np.load(file,allow_pickle=False)
    check(list(v.shape)==shape and v.dtype==np.float64 and np.isfinite(v).all() and (abs(v)<=1).all(),"scores")
    check([item["b"] for item in data["items"]]==rows[:,0].tolist() and
          all(len(item["arms"])==3 and all(bool(arm["audit"])==(item["b"] in (0,total-1))
              for arm in item["arms"]) for item in data["items"]),"coverage")
    return v,data["items"],obj["sha256"],data["seconds"]


def binding(lock,bank):
    pin = read("forecast.sha256.json")
    check(pin["forecast"]==digest(OUT/"forecast.json") and seal(lock)==pin["lock"] and
          pin["inputs"][bank]==digest(OUT/(bank+".json")),"seals")
    spec = lock["inputs"][bank]
    return dict(**pin,bank=bank,units=spec["units"],shape=spec["dimensions"],attrs=spec["units"],
                files=seal(spec["files"]),scripts=seal(lock["scripts"]))


def collect(bind,c,rows,write=None):
    hashes,seconds,items,vs = [],0.,[],[]
    check(rows.shape==(B,3251) and np.array_equal(rows[:,0],np.arange(B)),"b")
    for b in range(0,B,CHUNK):
        v,info,h,s = block(OUT,bind,c,rows[b:b+CHUNK],B,*(write or ()))
        hashes.append(h)
        seconds += s
        if not write:
            items.extend(info)
            vs.append(v)
        elif (b+CHUNK)%256==0:
            print(bind["bank"],c,b+CHUNK,round(seconds,2),flush=True)
    check(len(list(OUT.glob(f"pred_{bind['bank']}_{c}_*.npy")))==B//CHUNK,"extra")
    return dict(digest=seal(hashes),seconds=seconds),items,np.concatenate(vs) if vs else None


def run():
    lock = frozen()
    start,cpu = time.perf_counter(),time.process_time()
    done,failed = {},{}
    tracemalloc.start()
    for bank in BANKS:
        try:
            bind = binding(lock,bank)
            rows = get_plan(bank)
            xs,y,_ = inputs(bank,lock)
        except (OSError,ValueError,KeyError) as exc:
            failed[bank] = type(exc).__name__
            print("incomplete",bank,exc)
            continue
        done[bank] = {}
        for c in CONFIG:
            try:
                done[bank][c] = collect(bind,c,rows,(xs,y))[0]
            except (OSError,ValueError,FloatingPointError) as exc:
                failed[bank+"_"+c] = type(exc).__name__
                print("incomplete",bank,c,exc)
        del xs,y,rows
    confirm(OUT/"sealed.json",dict(done=done,failed=failed,pin=read("forecast.sha256.json")))
    if not (OUT/"memory.json").exists():
        save(OUT/"memory.json",dict(peak_bytes=tracemalloc.get_traced_memory()[1],
             cpu=time.process_time()-cpu,seconds=time.perf_counter()-start))
    tracemalloc.stop()
    print(done,failed)


if __name__=="__main__":
    run()
