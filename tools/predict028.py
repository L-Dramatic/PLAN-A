"""只对观测样本评分。封存绑定只传入摘要。"""
import json
import math
import time
import tracemalloc

import numpy as np

from freeze028 import CHUNK,CONFIG,OUT,check,confirm,digest,frozen,load,save,seal,sha


def slices(rows,c):
    a = rows[:,1:251]
    u = rows[:,251:1501].reshape(-1,250,5)
    v = rows[:,1501:].reshape(-1,100,5)
    check(c in CONFIG and rows.shape[1]==2001,"plan")
    if c=="A":
        return a,u[:,:,:2]
    return a[:,:100],u[:,:100] if c=="B" else v


def T(A,Bxy,V,H,r):
    check(r in (2,5) and all(x.dtype==np.float64 and np.isfinite(x).all() for x in (A,Bxy,V,H))
          and (A>0).all() and (V>0).all() and (H>=0).all(),"undefined")
    raw = V-H/r
    value = Bxy/np.sqrt(A*np.maximum(raw,V/4))
    check(np.isfinite(value).all(),"nonfinite")
    return value.clip(-1,1),int((raw<V/4).sum()),int((raw<=0).sum()),int((abs(value)>1).sum())


def independent(x,y,stats):
    m,r,q = y.shape
    if r==5:
        from score025 import score
        return score(*stats,m,r)[0]["T"]
    out = []
    for k in range(q):
        z = (y[:,0,k]+y[:,1,k])/2
        dx,dz = x[:,k]-math.fsum(x[:,k])/m,z-math.fsum(z)/m
        h = math.fsum((y[:,0,k]-y[:,1,k])**2)/(2*m)
        v = (dz@dz)/(m-1)
        out.append((dx@dz)/math.sqrt((dx@dx)*(m-1)*max(v-h/2,v/4)))
    return np.clip(out,-1,1)


def one(xs,y,a,u,b,deep):
    m,r = u.shape
    check(a.shape==(m,) and a.min()>=0 and a.max()<y.shape[1] and u.min()>=0 and u.max()<len(y),"indices")
    obs = y[u,a[:,None],:]
    z = obs.mean(1)
    h = obs.var(1,ddof=1).mean(0)
    dz = z-z.mean(0)
    v = (dz*dz).sum(0)/(m-1)
    duplicates = np.diff(np.sort(u,1),axis=1)==0
    meta = dict(b=int(b),distinct=len(np.unique(a)),duplicate=int(duplicates.sum()),
                repeated=int(duplicates.any(1).sum()),clip={},audit={})
    values = []
    for i,full in xs.items():
        x = full[a]
        dx = x-x.mean(0)
        stats = ((dx*dx).sum(0)/(m-1),(dx*dz).sum(0)/(m-1),v,h)
        t,f,n,clips = T(*stats,r)
        if deep:
            err = float(np.max(abs(t-independent(x,obs,stats))))
            check(err<1e-11,"audit")
            meta["audit"][i] = err
        meta.update(floor=f,nonpos=n)
        meta["clip"][i] = clips
        values.append(t)
    scores = np.stack(values)
    meta["means"] = scores.mean(1).tolist()
    return scores,meta


def checkpoint(folder,binding,c,rows,total,xs=None,y=None):
    a,u = slices(rows,c)
    path = folder/f"pred_{c}_{int(rows[0,0]):04d}.npy"
    meta = path.with_suffix(".json")
    shape = [len(rows),len(binding["attrs"]),binding["q"]]
    key = dict(binding=binding,c=c,total=total,shape=shape,config=CONFIG[c],
               plan=sha(np.column_stack([rows[:,0],a,u.reshape(len(rows),-1)])))
    if not meta.exists():
        check(xs is not None and not path.exists() and list(xs)==binding["attrs"],"missing block")
        start = time.perf_counter()
        pairs = [one(xs,y,p,s,b,b in (0,total-1)) for b,p,s in zip(rows[:,0],a,u,strict=True)]
        with path.open("xb") as f:
            np.save(f,np.stack([v for v,_ in pairs]),allow_pickle=False)
        data = dict(key=key,items=[item for _,item in pairs],digest=digest(path),
                    seconds=time.perf_counter()-start)
        save(meta,dict(data=data,sha256=seal(data)))
    obj = json.loads(meta.read_bytes())
    data = obj["data"]
    check(seal(data)==obj["sha256"] and data["key"]==key and digest(path)==data["digest"],"binding")
    v = np.load(path,allow_pickle=False)
    items = data["items"]
    check(list(v.shape)==shape and v.dtype==np.float64 and np.isfinite(v).all() and (abs(v)<=1).all()
          and np.array_equal(v.mean(2),[r["means"] for r in items]),"scores")
    check([r["b"] for r in items]==rows[:,0].tolist() and all(bool(r["audit"])==
          (r["b"] in (0,total-1)) for r in items),"coverage")
    return v,items,obj["sha256"],data["seconds"]


def collect(folder,binding,c,plan,chunk=CHUNK):
    parts = [checkpoint(folder,binding,c,plan[b:b+chunk],len(plan)) for b in range(0,len(plan),chunk)]
    check(len(list(folder.glob(f"pred_{c}_*.npy")))==len(parts),"extra blocks")
    end = dict(chunks=seal([p[2] for p in parts]),seconds=sum(p[3] for p in parts))
    return np.concatenate([p[0] for p in parts]),[r for p in parts for r in p[1]],end


def bind(lock,receipt):
    stamp = json.loads((OUT/"forecast.sha256.json").read_bytes())
    check(stamp==dict(sha256=digest(OUT/"forecast.json"),lock=seal(lock),inputs=seal(receipt))
          and receipt["lock"]==seal(lock),"two seals")
    return dict(**stamp,attrs=receipt["available"],q=receipt["shape"][-1])


def run():
    lock,plan = frozen()
    tracemalloc.start()
    xs,y,receipt = load(lock)
    binding = bind(lock,receipt)
    done,failed = {},{}
    for c in CONFIG:
        try:
            for b in range(0,len(plan),CHUNK):
                checkpoint(OUT,binding,c,plan[b:b+CHUNK],len(plan),xs,y)
                if (b+CHUNK)%512==0:
                    print(c,b+CHUNK,flush=True)
            done[c] = collect(OUT,binding,c,plan)[2]
        except (OSError,ValueError,FloatingPointError) as exc:
            print(c,"incomplete",exc)
            failed[c] = type(exc).__name__
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    confirm(OUT/"sealed.json",dict(binding=binding,done=done,failed=failed))
    if not (OUT/"memory.json").exists():
        save(OUT/"memory.json",dict(peak_bytes=peak))
    print(done,failed,peak)


if __name__=="__main__":
    run()
