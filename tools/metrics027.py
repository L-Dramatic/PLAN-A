"""封存后的有限经验总体、按 b 配对风险与诊断。"""
from itertools import combinations

import numpy as np

from freeze027 import CHUNK,METHODS,check


def truth(xs,y):
    mu = y.mean(0)
    d = mu-mu.mean(0)
    targets,info = {},{}
    for i,x in xs.items():
        c = x-x.mean(0)
        tau = (c*d).sum(0)/np.sqrt((c*c).sum(0)*(d*d).sum(0))
        alt = np.array([np.corrcoef(a,b)[0,1] for a,b in zip(x.T,mu.T,strict=True)])
        err = float(np.max(abs(alt-tau)))
        check(np.isfinite(tau).all() and err<1e-12,"truth")
        if i=="P" and x.shape==(300,2000):
            check(abs(tau.mean()-.2540725087412649)<1e-14,"026 target")
        targets[i] = tau
        info[i] = dict(mean=float(tau.mean()),max_abs=err)
    return targets,info


def gate(lo,hi):
    return "retain" if hi<0 else "stop" if lo>0 else "insufficient"


def combine(status):
    if "incomplete" in status:
        return "incomplete"
    if "stop" in status:
        return "stop"
    return "retain" if all(s=="retain" for s in status) else "insufficient"


def gaps(z):
    pairs = [np.square(z[i]-z[j]) for i,j in combinations(z,2)]
    return np.mean(pairs,axis=0)


def compare(scope,loss):
    rows = []
    means = loss.mean(0)
    best = METHODS[int(means[:-1].argmin())]
    for j,h in enumerate(METHODS[:-1]):
        diff = loss[:,-1]-loss[:,j]
        delta = float(diff.mean())
        se = float(diff.std(ddof=1)/np.sqrt(len(diff)))
        lo,hi = delta-3*se,delta+3*se
        a,b = np.sqrt(means[[j,-1]])
        rows.append(dict(scope=scope,control=h,n=len(loss),best=best,control_rmse=float(a),
            joint_rmse=float(b),rmse_drop=float(a-b),pct=float(100*(1-b/a)) if a else "NA",
            delta=delta,se=se,lower=lo,upper=hi,win=int((diff<0).sum()),loss=int((diff>0).sum()),
            tie=int((diff==0).sum()),worst_b=int(diff.argmax()),worst=float(diff.max()),
            best_b=int(diff.argmin()),best_delta=float(diff.min()),gate=gate(lo,hi)))
    return rows


def decision(losses):
    comparisons = []
    verdicts = {}
    for i,loss in losses.items():
        rows = compare(i,loss)
        verdicts[i] = combine([r["gate"] for r in rows])
        comparisons.extend(rows)
    verdicts["primary"] = combine([verdicts.get(i,"incomplete") for i in ("S","E")])
    return verdicts,comparisons


def assess(v,items,targets,chunk=CHUNK):
    n,k,h,q = v.shape
    check(len(items)==n and k==len(targets) and h==len(METHODS) and n%chunk==0 and
          np.isfinite(v).all() and (abs(v)<=1).all(),"coverage")
    tables = dict(summary=[],repeat=[],comparison=[],gaps=[],leave_one=[])
    z,losses,audits = {},{},{}
    for idx,(i,tau) in enumerate(targets.items()):
        meta = [r[i] for r in items]
        check([r["b"] for r in meta]==list(range(n)) and tau.shape==(q,) and
              np.isfinite(tau).all(),"target")
        target = float(tau.mean())
        e = v[:,idx]-tau
        z[i] = e.mean(2)
        losses[i] = z[i]**2
        single = np.square(e).mean(2)
        del e
        audits[i] = dict(first=meta[0]["audit"],last=meta[-1]["audit"],
                         **{a:sum(r[a] for r in meta) for a in ("score_ns","jk_ns")},
                         **{a:meta[0][a] for a in ("score_bytes","jk_bytes")})
        for j,method in enumerate(METHODS):
            jk = method=="T_JK"
            rows = []
            for b,r in enumerate(meta):
                extra = {a:r[a] if jk else "NA" for a in ("drop_n","drop_floor","drop_nonpos",
                         "drop_clip","raw_mean","excess_sum","excess_max")}
                rows.append(dict(attr=i,method=method,b=b,q=q,score=r["means"][j],target=target,
                    z=float(z[i][b,j]),single_mse=float(single[b,j]),floor=r["floor"],
                    nonpos=r["nonpos"],base_clip=r["clip"]["T"],clip=r["clip"][method],
                    raw_z=r["raw_mean"]-target if jk else "NA",**extra))
            tables["repeat"].extend(rows)
            mse = float(losses[i][:,j].mean())
            counts = {a:sum(r[a] for r in rows) if rows[0][a]!="NA" else "NA"
                      for a in ("floor","nonpos","base_clip","clip","drop_n","drop_floor",
                                "drop_nonpos","drop_clip","excess_sum")}
            raw = np.array([r["raw_z"] for r in rows]) if jk else None
            tables["summary"].append(dict(attr=i,method=method,n=n,nq=n*q,target=target,
                score=float(v[:,idx,j].mean()),bias=float(z[i][:,j].mean()),mse=mse,
                rmse=float(np.sqrt(mse)),single_mse=float(single[:,j].mean()),**counts,
                excess_max=max(r["excess_max"] for r in rows),
                raw_bias=float(raw.mean()) if jk else "NA",
                raw_rmse=float(np.sqrt((raw**2).mean())) if jk else "NA"))
    for i,j in combinations(z,2):
        target = float(targets[i].mean()-targets[j].mean())
        for t,method in enumerate(METHODS):
            err = z[i][:,t]-z[j][:,t]
            pred = target+err
            tables["gaps"].append(dict(pair=i+"-"+j,method=method,n=n,target=target,
                gap=float(pred.mean()),bias=float(err.mean()),rmse=float(np.sqrt((err**2).mean())),
                mae=float(abs(err).mean()),reverse=int((pred*target<0).sum()),
                ties=int((pred==0).sum()),truth_ties=n if target==0 else 0))
    identity = "NA"
    if k==3:
        avg = np.mean(list(losses.values()),0)
        common = np.mean(list(z.values()),0)**2
        g = losses["G"] = gaps(z)
        identity = float(abs(avg-common-g/3).max())
        check(identity<1e-14,"decomposition")
    verdicts,rows = decision(losses)
    for r in rows:
        j = METHODS.index(r["control"])
        for field,x in (("avg_delta",avg),("common_delta",common),("gap_third",g/3)) if r["scope"]=="G" else ():
            r[field] = float((x[:,-1]-x[:,j]).mean())
        for field in ("avg_delta","common_delta","gap_third"):
            r.setdefault(field,"NA")
    tables["comparison"] = rows
    changes = dict.fromkeys(verdicts,0)
    for b in range(0,n,chunk):
        reduced = {i:np.delete(l,slice(b,b+chunk),axis=0) for i,l in losses.items()}
        sub,rows = decision(reduced)
        for i,s in sub.items():
            changes[i] += int(s!=verdicts[i])
        for r in rows:
            tables["leave_one"].append(dict(omit=b//chunk,primary=sub["primary"],
                verdict=sub[r["scope"]],**{a:r[a] for a in ("scope","control","n","delta",
                "se","lower","upper","gate")}))
    return dict(verdicts=verdicts,changes=changes,identity=identity,audits=audits),tables
