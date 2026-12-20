"""022 配对、两档判据及预设诊断。主判定函数没有参考输入。"""
import math

import numpy as np

from freeze022 import GROUPS, require

EPS = 1e-12
SCORES = ("rho","theta","N","A","C","H")
MARGINS = ("positive","lower","upper")
QUANTILES = (5,25,50,75,95)


def pair(items,s,m,k):
    panels = ("M",) if m==200 else ("L","Rhalf")
    require(m in (100,200),"m")
    rows = [[[items.get((s,b,p,j),{}) for j in GROUPS] for p in panels] for b in range(200)]
    x = np.array([[[z.get(k) for z in panel] for panel in row] for row in rows],dtype=float)
    clean = np.array([all(z.get("floor")==0 and z.get("clip")==0 for panel in row for z in panel)
                      for row in rows])
    blocks = x[:,:,:4]
    grouped = blocks.mean(axis=2).mean(axis=1)
    direct = x[:,:,4].mean(axis=1)
    below = (blocks.mean(axis=1)<direct[:,None]).any(axis=1)
    return grouped,direct,below,clean


def gap(x,y):
    if not len(y) or not np.isfinite(x).all() or not np.isfinite(y).all() or abs(y.mean())<=EPS:
        return None
    return float(100*(x.mean()/y.mean()-1))


def margins(a,b):
    # a=g100, b=g200
    if a is None or b is None or not (math.isfinite(a) and math.isfinite(b)):
        return dict.fromkeys(("factor",*MARGINS,"minimum"))
    v = b,a-1.5*b,2.5*b-a
    return dict(factor=a/b if abs(b)>EPS else None,positive=b,lower=v[1],upper=v[2],minimum=min(v))


def verdict(lines):
    if len(lines)!=2 or any(z["minimum"] is None for z in lines):
        return "incomplete"
    return "retain" if all(z["minimum"]>0 for z in lines) else "stop"


def primary(items):
    c = {(s,m):pair(items,s,m,"C")[:2] for s in (0,1) for m in (100,200)}
    def compute(s,omit):
        record = dict(stream=s)
        for m in (100,200):
            x,y = c[s,m]
            if omit is not None:
                x,y = np.delete(x,omit),np.delete(y,omit)
            record[f"n{m}"] = int((np.isfinite(x)&np.isfinite(y)).sum())
            record[f"g{m}"] = gap(x,y)
        return dict(**record,**margins(record["g100"],record["g200"]))
    full = [compute(s,None) for s in (0,1)]
    leaves = []
    for b in range(200):
        lines = [compute(s,b) for s in (0,1)]
        for s,line in enumerate(lines):
            flags = {k+"_flip":int(line[k]*full[s][k]<0) if None not in (line[k],full[s][k]) else None
                     for k in MARGINS}
            leaves.append(dict(omit_b=b,**line,**flags,decision=verdict(lines)))
    return dict(decision=verdict(full),streams=full),leaves


def counts(d):
    return dict(n=len(d),pos=int((d>0).sum()),neg=int((d<0).sum()),zero=int((d==0).sum()))


def diagnostics(items):
    out = []
    for s in (0,1):
        for k in SCORES:
            lines = []
            for m in (100,200):
                x,y,below,clean = pair(items,s,m,k)
                ok = np.isfinite(x)&np.isfinite(y)
                d = (x-y)[ok]
                q = {f"q{i:02}":float(np.percentile(d,i)) if len(d) else None for i in QUANTILES}
                flags = {"clean_"+name:v for name,v in counts(d[clean[ok]]).items()}
                lines.append(dict(stream=s,m=m,score=k,**counts(d),g=gap(x,y),
                    B_mean=float(x.mean()) if ok.all() else None,P_mean=float(y.mean()) if ok.all() else None,
                    mean=float(d.mean()) if len(d) else None,sd=float(d.std(ddof=1)) if len(d)>1 else None,
                    minimum=float(d.min()) if len(d) else None,maximum=float(d.max()) if len(d) else None,
                    **q,any_lower=int(below[ok].sum()),**flags))
            a,b = (z["g"] for z in lines)
            for z in lines:
                z["g100_minus_g200"] = a-b if None not in (a,b) else None
                out.append(z)
    return out


def reference_stats(items,ref):
    out = []
    for s in (0,1):
        for m in (100,200):
            for k in ("C","H"):
                for kind,v in zip(("B","P"),pair(items,s,m,k)[:2]):
                    e = v-np.asarray(ref,dtype=float)
                    e = e[np.isfinite(e)]
                    out.append(dict(stream=s,m=m,score=k,path=kind,n=len(e),
                        bias=float(e.mean()) if len(e) else None,sd=float(e.std(ddof=1)) if len(e)>1 else None,
                        rmse=float(np.sqrt(np.mean(e*e))) if len(e) else None))
    return out
