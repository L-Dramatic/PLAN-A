"""按 b 配对的交换与四块诊断。差按百分点，行内增减保持原分数单位。"""
import csv
import itertools
import math

import numpy as np

from freeze021 import PRIOR, require

SCORES = "CNHG"
FIELDS = ("N K U rho theta F lambda t beta_m beta_100 C A H G L D amp_mean covariance clip_loss "
          "floor clip fallback invalid_q zero_g zero_v den_tiny den_nonpos z_nan z_inf valid reason").split()
KEYS = list(itertools.product(range(2),range(200)))
BASE = ("I","J","swap")
MARGINS = ("e0","e1","neg_swapped")
EPS = 1e-12


def history():
    items = {}
    with (PRIOR/"repeat.csv").open(encoding="utf8",newline="") as f:
        for x in csv.DictReader(f):
            if x["method"]!="S":
                continue
            a,b,r = (int(x[k]) for k in ("stream","b","r"))
            require(r in (5,20) and int(x["m"])==200,"old design")
            key = (a,b,"I" if r==5 else "J")
            require(key not in items,"duplicate")
            items[key] = {k:(x[k] if k=="reason" else float(x[k]) if x[k] else None) for k in FIELDS}
    require(set(items)==set(itertools.product(range(2),range(200),("I","J"))),"history")
    with (PRIOR/"summary.csv").open(encoding="utf8") as f:
        diag = [x for x in csv.DictReader(f) if x["method"]=="S" and x["score"]=="C"]
    require(len(diag)==2 and {x["stream"] for x in diag}=={"0","1"},"old diagonal")
    return items,[float(x["g"])*100 for x in sorted(diag,key=lambda x:x["stream"])]


def vector(items,a,label,k):
    def read(b):
        x = items.get((a,b,label))
        return x[k] if x and x["valid"] else np.nan
    return np.array([read(b) for b in range(200)],dtype=float)


def ratio(x,y):
    if not len(x) or not np.isfinite(x).all() or not np.isfinite(y).all() or abs(y.mean())<=EPS:
        return None
    return float(100*(x.mean()/y.mean()-1))


def contrast(g00,g01,g10,g11):
    base = dict(g00=g00,g01=g01,g10=g10,g11=g11)
    if None in base.values():
        return dict(**base,**dict.fromkeys("original swapped e0 e1 seed subset interaction neg_swapped minimum".split()))
    orig,swap = g11-g00,g10-g01
    e0,e1 = g01-g00,g11-g10
    seed,subset = (orig-swap)/2,(orig+swap)/2
    require(abs(seed-(e0+e1)/2)<=EPS and abs(seed+subset-orig)<=EPS,"decomposition")
    return dict(**base,original=orig,swapped=swap,e0=e0,e1=e1,seed=seed,subset=subset,
                interaction=e1-e0,neg_swapped=-swap,minimum=min(e0,e1,-swap))


def classify(row,diag=None):
    if row["minimum"] is None or (diag is not None and
           any(abs(x-y)>EPS for x,y in zip((row["g00"],row["g11"]),diag))):
        return "incomplete"
    return "retain" if row["minimum"]>0 else "stop"


def exchange(items,k,omit=None):
    keep = np.arange(200)!=omit if omit is not None else np.ones(200,dtype=bool)
    cells,ns = [],[]
    for a in (0,1):
        y = vector(items,a,"J",k)[keep]
        for source in (0,1):
            x = vector(items,a,"I" if a==source else "swap",k)[keep]
            ns.append(int((np.isfinite(x)&np.isfinite(y)).sum()))
            cells.append(ratio(x,y))
    return dict(zip(("n00","n01","n10","n11"),ns),**contrast(*cells))


def primary(items,diag):
    full = exchange(items,"C")
    decision = classify(full,diag)
    leaves = []
    for b in range(200):
        line = exchange(items,"C",b)
        flips = {k+"_flip":int(line[k]*full[k]<0) if None not in (line[k],full[k]) else None for k in MARGINS}
        leaves.append(dict(omit_b=b,**line,**flips,decision=classify(line)))
    return dict(decision=decision,**full),leaves


def changes(items):
    out = []
    for a in (0,1):
        v = [vector(items,a,"I" if a==source else "swap","C") for source in (0,1)]
        d = v[1]-v[0]
        keep = np.flatnonzero(np.isfinite(d))
        z = d[keep]
        out.append(dict(stream=a,n=len(z),positive=int((z>0).sum()),negative=int((z<0).sum()),
            zero=int((z==0).sum()),mean=float(z.mean()) if len(z) else None,
            sd=float(z.std(ddof=1)) if len(z)>1 else None,minimum=float(z.min()) if len(z) else None,
            min_b=int(keep[z.argmin()]) if len(z) else None,maximum=float(z.max()) if len(z) else None))
    return out


def diagnostics(items):
    stats,covs = [],[]
    for k in SCORES:
        row = exchange(items,k)
        diff = []
        for a in (0,1):
            y = vector(items,a,"J",k)
            x = np.column_stack([vector(items,a,label,k) for label in ("I","B1","B2","B3")])
            z = x-y[:,None]
            n = int(np.isfinite(z).all(1).sum())
            row[f"block_n{a}"] = n
            diff.append(ratio(x.mean(1),y))
            if k=="C":
                cov = np.cov(z.T,ddof=1) if n==200 else None
                den = float(cov.trace()) if cov is not None else None
                v = float(z.mean(1).var(ddof=1)) if cov is not None else None
                if cov is not None:
                    require(abs(float(cov.sum())-16*v)<=EPS,"covariance")
                covs.append(dict(stream=a,n=n,**{f"c{i}{j}":float(cov[i,j]) if cov is not None else None
                    for i in range(4) for j in range(4)},trace=den,var_mean=v,
                    ratio=16*v/den if den and den>0 else None))
        delta = diff[1]-diff[0] if None not in diff else None
        rel = abs(delta/row["original"]) if k=="C" and row["original"] and delta is not None else None
        stats.append(dict(score=k,**row,block0=diff[0],block1=diff[1],block_diff=delta,C_abs_ratio=rel))
    return stats,changes(items),covs
