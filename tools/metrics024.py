"""024 固定预报、配对诊断与同步重抽。"""
from collections import Counter
import math

import numpy as np

from freeze024 import BOOT, GROUPS, HI, LO, NBOOT, P, V, X, Y, require
from metrics022 import EPS, gap
from metrics023 import SCORES, h, mechanism, weight

PAIR = ("C","theta","C_fixed")
MAIN = ("C","theta","W","C_fixed")


def primary(z):
    keys = "z lower upper e0 e1 e2 abs0 abs1 abs2 outside".split()
    if z is None or not math.isfinite(z):
        return dict(**dict.fromkeys(keys),nearest="invalid",decision="incomplete")
    errors = [z-v for v in V]
    low,high = z-LO,HI-z
    closest = ("tie" if z in (LO,HI) else "v0" if z<LO else "v2" if z>HI else "v1")
    return dict(zip(keys,[z,low,high,*errors,*map(abs,errors),max(0.,V[0]-z,z-V[2])],strict=True),
                nearest=closest,decision="retain" if min(low,high)>0 else "stop")


def decompose(items):
    errors = []
    for (b,p,k),z in items.items():
        w = z["W"] = weight(z)
        j = weight(items[b,p,"J"])
        z["C_fixed"] = None
        if w is not None and z["theta"] is not None:
            if z["C"] is not None:
                errors.append(abs(h(z["theta"]*w)-z["C"]))
            if j is not None:
                z["C_fixed"] = h(z["theta"]*j)
        if z["C_fixed"] is None:
            z["reason"] = ",".join(filter(None,[z["reason"],"fixed_W_unavailable"]))
    require(max(errors,default=0)<=EPS,"C identity")
    return dict(n=len(errors),max_abs=max(errors,default=None))


def pair(items,m,k):
    require(m in (200,400),"size")
    names = ("M",) if m==400 else ("L","Rhalf")
    data = np.array([[[items[b,p,g][k] for g in GROUPS] for p in names] for b in range(200)],float)
    x,y = data[:,:,:4].mean(2).mean(1),data[:,:,4].mean(1)
    if m==400 and np.isfinite(y).all():
        require((y==y[0]).all(),"P400")
    return x,y


def paired(two,four):
    def q(t):
        x,y = t
        ok = np.isfinite(x)&np.isfinite(y)&(abs(y)>EPS)
        return 100*(np.divide(x,y,out=np.full_like(x,np.nan),where=ok)-1)
    a,b = q(two),q(four)
    ok = np.isfinite(a)&np.isfinite(b)
    d = (a-b)[ok]
    off = (a[:,None]-b[None,:])[~np.eye(len(a),dtype=bool)]
    off = off[np.isfinite(off)]
    sd = float(d.std()) if len(d) else None
    mis = float(off.std()) if len(off) else None
    corr = float(np.corrcoef(a[ok],b[ok])[0,1]) if len(d)>1 and min(a[ok].std(),b[ok].std())>0 else None
    return dict(n=len(d),missing=len(a)-len(d),pos=int((d>0).sum()),neg=int((d<0).sum()),
                zero=int((d==0).sum()),corr=corr,sd=sd,off_n=len(off),off_missing=len(a)*(len(a)-1)-len(off),
                off_sd=mis,ratio=mis/sd if sd and mis is not None else None)


def bootstrap(grid):
    rng = np.random.default_rng(BOOT)
    chunks = []
    for _ in range(NBOOT//1000):
        idx = rng.integers(200,size=(1000,200))
        def calc(k,m):
            x,y = (a[idx].mean(1) for a in grid[k,m])
            ok = np.isfinite(x)&np.isfinite(y)&(abs(y)>EPS)
            return 100*(np.divide(x,y,out=np.full_like(x,np.nan),where=ok)-1)
        chunks.append((calc("C",400),calc("theta",200)-calc("theta",400)))
    z,d = np.concatenate(chunks,axis=1)
    counts = Counter(primary(float(x))["nearest"] for x in z)
    quant = {}
    for k,x in dict(z=z,lower=z-LO,upper=HI-z,delta=d).items():
        valid = x[np.isfinite(x)]
        quant[k] = dict(n=len(valid),missing=NBOOT-len(valid),
            values=np.quantile(valid,[.025,.5,.975]).tolist() if len(valid) else None)
    return dict(quantiles=quant,counts={k:counts[k] for k in ("v0","v1","v2","tie","invalid")},
                fractions={k:counts[k]/NBOOT for k in ("v0","v1","v2","tie","invalid")})


def difference(x,y):
    return None if x is None or y is None else x-y


def evaluate(grid,idx):
    out = {}
    for k in MAIN:
        for m in (200,400):
            x,y = (t[idx] for t in grid[k,m])
            out[k+"_n"+str(m)] = int((np.isfinite(x)&np.isfinite(y)).sum())
            out[k+"_g"+str(m)] = gap(x,y)
    out.update(primary(out["C_g400"]))
    out.update(mechanism(out["theta_g200"],out["theta_g400"],P))
    out["relative_error_pct"] = 100*out["signed_error"]/P if out["hit"] is not None else None
    for m in ("200","400"):
        out["D"+m] = difference(out["C_g"+m],out["C_fixed_g"+m])
    for name,k in (("D","D"),("fixed","C_fixed_g")):
        x,y = out[k+"200"],out[k+"400"]
        for scale,label in ((1,"same"),(.5,"half")):
            out[name+"_"+label] = abs(y-x*scale) if None not in (x,y) else None
    return out


def stats(items):
    identity = decompose(items)
    grid,diag = {},[]
    for k in SCORES:
        for m in (200,400):
            x,y = grid[k,m] = pair(items,m,k)
            ok = np.isfinite(x)&np.isfinite(y)
            d = (x-y)[ok]
            diag.append(dict(score=k,m=m,n=len(d),g=gap(x,y),B_mean=float(x.mean()) if ok.all() else None,
                P_mean=float(y.mean()) if ok.all() else None,mean=float(d.mean()) if len(d) else None,
                sd=float(d.std()) if len(d) else None,minimum=float(d.min()) if len(d) else None,
                maximum=float(d.max()) if len(d) else None,pos=int((d>0).sum()),neg=int((d<0).sum()),
                zero=int((d==0).sum())))
    main = evaluate(grid,slice(None))
    leaves = [dict(omit_b=b,**evaluate(grid,np.arange(200)!=b)) for b in range(200)]
    batches = [dict(batch=j,**evaluate(grid,slice(j*20,j*20+20))) for j in range(10)]
    gate = dict(summary=main,identity=identity,bootstrap=bootstrap(grid),
                paired={k:paired(grid[k,200],grid[k,400]) for k in PAIR})
    return gate,dict(summary=[main],diagnostics=diag,leave_one=leaves,batches=batches)
