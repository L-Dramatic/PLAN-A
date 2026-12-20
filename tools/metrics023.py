"""023 分面板主检验与不参与主判的 theta 预测。"""
import math

import numpy as np

from freeze023 import GROUPS, PANELS, require
from metrics022 import EPS, gap, margins, pair, verdict

SCORES = ("C","theta","rho","N","A","H","W","C_fixed")


def h(t):
    return 6*math.asin(max(-1.,min(1.,t))/2)/math.pi


def weight(x):
    if x["fallback"] or x["rho"] is None or x["U"] is None or abs(x["rho"])<=EPS:
        return None
    return 2*math.sin(math.pi*max(-1.,min(1.,x["U"]))/6)/x["rho"]


def decompose(items):
    errors = []
    for (a,b,p,k),x in items.items():
        w = x["W"] = weight(x)
        j = weight(items[a,b,p,"J"])
        x["C_fixed"] = None
        if w is not None and x["theta"] is not None:
            if x["C"] is not None:
                errors.append(abs(h(x["theta"]*w)-x["C"]))
            if j is not None:
                x["C_fixed"] = h(x["theta"]*j)
    require(max(errors,default=0.)<=EPS,"C identity")
    return dict(n=len(errors),max_abs=max(errors,default=None))


def mechanism(x,y,p):
    if None in (x,y) or not all(map(math.isfinite,(x,y))):
        return dict.fromkeys("delta signed_error abs_error zero_error double_error lower_p upper_p hit".split())
    d = x-y
    return dict(delta=d,signed_error=d-p,abs_error=abs(d-p),zero_error=abs(d),double_error=abs(d-2*p),
                lower_p=d-.5*p,upper_p=1.5*p-d,hit=int(.5*p<d<1.5*p))


def theta_verdict(rows):
    flags = [x["hit"] for x in rows]
    return "untested" if None in flags else "hit" if all(flags) else "miss"


def stats(items,p):
    identity = decompose(items)
    values,diag = {},[]
    for a in (0,1):
        for k in SCORES:
            for m in (100,200):
                x,y,below,clean = pair(items,a,m,k)
                values[a,k,m] = x,y
                ok = np.isfinite(x)&np.isfinite(y)
                d = (x-y)[ok]
                if m==200 and ok.all():
                    require(np.all(y==y[0]),"P200 must be constant")
                diag.append(dict(a=a,score=k,m=m,n=len(d),g=gap(x,y),
                    B_mean=float(x.mean()) if ok.all() else None,P_mean=float(y.mean()) if ok.all() else None,
                    mean=float(d.mean()) if len(d) else None,sd=float(d.std(ddof=1)) if len(d)>1 else None,
                    minimum=float(d.min()) if len(d) else None,maximum=float(d.max()) if len(d) else None,
                    pos=int((d>0).sum()),neg=int((d<0).sum()),zero=int((d==0).sum()),
                    any_lower=int(below[ok].sum()),clean=int(clean[ok].sum())))
    def evaluate(a,idx):
        rec = dict(a=a)
        for k in ("C","theta"):
            for m in (100,200):
                x,y = [z[idx] for z in values[a,k,m]]
                rec[k+"_n"+str(m)] = int((np.isfinite(x)&np.isfinite(y)).sum())
                rec[k+"_g"+str(m)] = gap(x,y)
        rec.update(margins(rec["C_g100"],rec["C_g200"]))
        rec.update(mechanism(rec["theta_g100"],rec["theta_g200"],p))
        return rec
    main = [evaluate(a,slice(None)) for a in (0,1)]
    leaves,groups = [],[]
    for b in range(200):
        sub = [evaluate(a,np.arange(200)!=b) for a in (0,1)]
        for a,z in enumerate(sub):
            flips = {k+"_flip":int(z[k]*main[a][k]<0) if None not in (z[k],main[a][k]) else None
                     for k in ("positive","lower","upper","lower_p","upper_p")}
            leaves.append(dict(omit_b=b,**z,**flips,decision=verdict(sub),theta_decision=theta_verdict(sub)))
    for a in (0,1):
        for j in range(10):
            rec = evaluate(a,slice(j*20,(j+1)*20))
            x,y = rec["C_g100"],rec["C_g200"]
            groups.append(dict(batch=j,**rec,C_diff=x-y if None not in (x,y) else None))
    gate = dict(primary=verdict(main),theta=theta_verdict(main),summary=main,identity=identity)
    return gate,dict(summary=main,diagnostics=diag,leave_one=leaves,batches=groups)
