"""五折试跑。estimate 仅接收一个 b 的 25 个位置。"""
from itertools import combinations
import json
import time

import numpy as np

from freeze029 import ATTR,CHUNK,OUT,check,confirm,frozen,load,save,seal,sha

PAIRS = list(combinations(range(4),2))
OVERLAP = np.array([[len(set(i)&set(j)) for j in PAIRS] for i in PAIRS])
GAPS = ["S-E","S-P","E-P"]
SCOPES = [*ATTR,*GAPS,"G","ind"]


def moments(u,denom=4):
    x = u-u.mean(0)
    cov = (x.T@x)/denom
    return np.array([cov[OVERLAP==k].mean() for k in range(3)])


def forecast(v):
    v0,v1,v2 = map(float,v)
    c = [v0,4*(v1-v0),2*(v2-2*v1+v0)]
    losses = [v2/225,(.3*v0+.6*v1+.1*v2)/100]
    alt = [(c[0]+c[1]/r+c[2]/(r*(r-1)))/m for m,r in ((225,2),(100,5))]
    check(np.isfinite([*c,*losses,*alt]).all(),"nonfinite forecast")
    err = max(abs(x-y) for x,y in zip(losses,alt))
    check(err<1e-12*max(1.,*map(abs,alt)),"formula")
    return dict(v0=v0,v1=v1,v2=v2,C0=c[0],C1=c[1],C2=c[2],Ap=losses[0],B=losses[1],
                choice="Ap" if losses[0]<losses[1] else "B",formula_error=err)


def fold(xs,y,hold):
    train = ~hold
    z = y[train].mean(1)
    dz = z-z.mean(0)
    V = (dz*dz).sum(0)/19
    H = y[train].var(1,ddof=1).mean(0)
    raw = V-H/4
    D = np.maximum(raw,V/4)
    zero = (V==0)|(z==z[0]).all(0)
    diag = dict(zeroV=int(zero.sum()),floor=int((raw<V/4).sum()),nonpos=int((raw<=0).sum()))
    u = None if zero.any() else (y[hold]-z.mean(0))/np.sqrt(D)
    values = {}
    for i,x in xs.items():
        a = x[train]
        dx = a-a.mean(0)
        A = (dx*dx).sum(0)/19
        bad = (A==0)|(a==a[0]).all(0)
        diag["zero"+i] = int(bad.sum())
        if bad.any() or u is None:
            diag["clip"+i] = "NA"
            continue
        before = (dx*dz).sum(0)/19/np.sqrt(A*D)
        check(np.isfinite(before).all(),"pilot correlation")
        diag["clip"+i] = int((abs(before)>1).sum())
        t = before.clip(-1,1)
        h = (x[hold]-a.mean(0))/np.sqrt(A)
        values[i] = np.stack([((h*(u[:,j]+u[:,k])-t*(h*h+u[:,j]*u[:,k]))/2).mean(1)
                              for j,k in PAIRS],axis=1)
    for gap in GAPS:
        i,j = gap.split("-")
        if i in values and j in values:
            values[gap] = values[i]-values[j]
    return {i:moments(x) for i,x in values.items()},diag


def estimate(xs,y):
    check(y.shape[:2]==(25,4) and np.isfinite(y).all() and set(xs)==set(ATTR) and
          all(x.shape==(25,y.shape[2]) and np.isfinite(x).all() for x in xs.values()),"pilot input")
    with np.errstate(invalid="raise",divide="raise",over="raise"):
        parts,counts = zip(*(fold(xs,y,np.arange(25)%5==k) for k in range(5)))
        v = {i:np.mean([a[i] for a in parts],axis=0) for i in SCOPES[:6] if all(i in a for a in parts)}
        if all(i in v for i in ATTR):
            v["G"] = np.mean([v[i] for i in GAPS],axis=0)
            v["ind"] = np.mean([v[k[0]]+v[k[-1]] for k in GAPS],axis=0)
        rows = {}
        for i in SCOPES:
            required = ATTR if i in ("G","ind") else i.split("-")
            reason = "+".join(key for key in ["zeroV",*("zero"+k for k in required)]
                              if any(d[key] for d in counts))
            check(bool(reason)==(i not in v),"fallback")
            rec = forecast(v[i]) if not reason else dict.fromkeys(
                ["v0","v1","v2","C0","C1","C2","Ap","B","formula_error"],"NA")
            if reason:
                rec["choice"] = "B"
            rows[i] = dict(**rec,fallback=int(bool(reason)),reason=reason or "none")
    return dict(rows=rows,folds=list(counts))


def slices(rows,m,r):
    check(rows.shape[1]==1501 and rows.dtype==np.int64,"plan")
    return rows[:,1:m+1],rows[:,251:].reshape(-1,250,5)[:,:m,:r]


def binding(receipt):
    return dict(lock=receipt["lock"],inputs=seal(receipt),unit=receipt["member"],shape=receipt["shape"])


def checkpoint(folder,key,rows,xs=None,y=None):
    path = folder/f"pilot_{int(rows[0,0]):04d}.json"
    a,u = slices(rows,25,4)
    link = dict(binding=key,plan=sha(np.column_stack([rows[:,0],a,u.reshape(len(rows),-1)])),
                size=[len(rows),25,4,key["shape"][-1]])
    if not path.exists():
        check(xs is not None,"missing pilot")
        start = time.perf_counter()
        items = [dict(b=int(b),**estimate({i:x[p] for i,x in xs.items()},y[t,p[:,None],:]))
                 for b,p,t in zip(rows[:,0],a,u,strict=True)]
        data = dict(link=link,items=items,seconds=time.perf_counter()-start)
        save(path,dict(data=data,sha256=seal(data)))
    obj = json.loads(path.read_bytes())
    data = obj["data"]
    check(seal(data)==obj["sha256"] and data["link"]==link and
          [t["b"] for t in data["items"]]==rows[:,0].tolist(),"pilot binding")
    for item in data["items"]:
        check(len(item["folds"])==5 and set(item["rows"])==set(SCOPES) and
              all(t["choice"] in ("Ap","B") for t in item["rows"].values()),"pilot rows")
    return data["items"],obj["sha256"],data["seconds"]


def collect(folder,key,plan,chunk=CHUNK):
    parts = [checkpoint(folder,key,plan[b:b+chunk]) for b in range(0,len(plan),chunk)]
    check(len(list(folder.glob("pilot_*.json")))==len(parts),"pilot count")
    return [t for p in parts for t in p[0]],dict(binding=key,chunks=seal([p[1] for p in parts]),
                                                seconds=sum(p[2] for p in parts))


def run():
    lock,plan = frozen()
    xs,y,receipt = load(lock)
    key = binding(receipt)
    for b in range(0,len(plan),CHUNK):
        checkpoint(OUT,key,plan[b:b+CHUNK],xs,y)
        if (b+CHUNK)%512==0:
            print("pilot",b+CHUNK)
    _,end = collect(OUT,key,plan)
    confirm(OUT/"choices.json",end)
    print(end)


if __name__=="__main__":
    run()
