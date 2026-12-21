"""逐单元先平方。所有风险差均按 b 配对。"""
import numpy as np
from freeze038 import CONFIG,UNITS,B,Q,CHUNK,check
from recompute038 import RULES


def stats(d,ids):
    n = len(d)
    check(n==len(ids)>1 and np.isfinite(d).all(),"pairing")
    avg = float(d.mean())
    se = float(d.std(ddof=1)/np.sqrt(n))
    lo,hi = avg-3*se,avg+3*se
    return dict(n=n,mean=avg,mcse=se,lower=lo,upper=hi,
                sign="negative" if hi<0 else "positive" if lo>0 else "uncertain",
                neg=int((d<0).sum()),pos=int((d>0).sum()),ties=int((d==0).sum()),
                minimum=float(d.min()),min_b=int(ids[d.argmin()]),
                maximum=float(d.max()),max_b=int(ids[d.argmax()]))


def risk(err):
    bias = (err.mean(0)**2).mean()
    var = err.var(0).mean()
    mse = (err**2).mean()
    check(abs(bias+var-mse)<1e-13,"risk")
    return dict(bias2=bias,var=var,mse=mse,rmse=np.sqrt(mse))


def verdict(pair):
    if not pair:
        return "incomplete"
    if pair["verdict"]=="unchanged":
        return "unchanged"
    return "confirm" if pair["upper"]<0 else "refute" if pair["lower"]>0 else "insufficient"


def compare(y,x,h,ids):
    a,b=x-h,y-h
    info=stats((b*b-a*a).mean(1),ids)
    v,w=risk(a),risk(b)
    delta=info.pop("mean")
    db=w["bias2"]-v["bias2"]
    dv=w["var"]-v["var"]
    ds=(y.var(0)-x.var(0)).mean()
    step=y-x
    cov=-2*((step-step.mean(0))*(h-h.mean(0))).mean()
    drift=step.mean()
    check(abs(delta-db-dv)<1e-13 and abs(dv-ds-cov)<1e-13,"identity")
    left,right=b.mean(1),a.mean(1)
    return dict(delta=delta,**info,verdict="unchanged" if np.array_equal(y,x) else
                dict(negative="improve",positive="harm",uncertain="insufficient")[info["sign"]],
                rmse_left=w["rmse"],rmse_right=v["rmse"],signed_left=b.mean(),signed_right=a.mean(),
                change_pct=100*(w["rmse"]/v["rmse"]-1) if v["rmse"] else "NA",
                d_bias2=db,d_var=dv,d_score_var=ds,minus2cov=cov,drift=drift,
                shift=delta/(2*drift) if drift else "NA",
                neg_pos=int(((right<0)&(left>0)).sum()),pos_neg=int(((right>0)&(left<0)).sum()),
                same=int((left*right>0).sum()),zero=int(((left==0)|(right==0)).sum()))


def omit(y,x,h,units):
    ids=np.arange(len(h))
    full=compare(y,x,h,ids)
    for kind,seq in (("block",range(len(h)//CHUNK)),("unit",units)):
        for j in seq:
            keep=ids[ids//CHUNK!=j] if kind=="block" else ids
            cols=np.array(units)!=j if kind=="unit" else slice(None)
            d=compare(*(v[keep][:,cols] for v in (y,x,h)),keep)
            yield dict(kind=kind,omitted=j,**d,decision=verdict(d),
                       decision_change=int(verdict(d)!=verdict(full)))


def pool(key,arr,h,tables):
    target=np.stack([h]*4)
    def add(name,t):
        if t is None:
            tables["pooled"].append(dict(**key,score=name,count=target.size,rmse="NA",outside="NA"))
            return
        tables["pooled"].append(dict(**key,score=name,count=t.size,
            rmse=np.sqrt(np.mean((t-target)**2)),outside=int((np.abs(t)>1).sum())))
    for s in RULES:
        add(s,np.stack([arr[c,s] for c in CONFIG]))
    orig=np.stack([arr[c,"Orig"] for c in CONFIG])
    for name,labels in [("fit_all",["all"]*4),("fit_r",["2","3","2","3"]),("fit_cfg",list(CONFIG))]:
        out=np.empty_like(orig)
        ok=True
        for tag in dict.fromkeys(labels):
            sel=np.array(labels)==tag
            a,b=orig[sel],target[sel]
            den=np.sum(a*a)
            k=np.sum(a*b)/den if den else "NA"
            if den:
                out[sel]=k*a
            else:
                ok=False
            tables["constants"].append(dict(**key,fit=name,group=tag,count=a.size,k=k,
                outside=int((abs(k*a)>1).sum()) if den else "NA",
                rmse=np.sqrt(np.mean((a*k-b)**2)) if den else "NA"))
        add(name,out if ok else None)


def analyze(bank,attr,rows,refs,tables):
    units=UNITS[bank]
    ids=np.arange(B)
    def read(rows):
        ordered=sorted(rows,key=lambda t:(t["b"],t["unit"]))
        check([(z["b"],z["unit"]) for z in ordered]==[(b,u) for b in ids for u in units],"coverage")
        return lambda k:np.array([z[k] for z in ordered]).reshape(B,len(units))
    ref=read(refs)
    h,th=ref("H"),ref("theta")
    a={}
    key=dict(bank=bank,attr=attr)
    for cfg in CONFIG:
        get=read([z for z in rows if z["config"]==cfg])
        check(np.array_equal(h,get("H")) and np.array_equal(th,get("theta_H")),"common H")
        for s in RULES+["theta"]:
            a[cfg,s]=get(s)
        scale=get("G0")/get("G") if "NA" not in get("G").astype(str) else None
        fields={k:get(k).mean() for k in ("N","K","s","p","theta","F","chat","Orig","Ratio","mult_Ratio")}
        tables["components"].append(dict(**key,config=cfg,**fields,
            scale=scale.mean() if scale is not None else "NA",move=(get("Ratio")-get("Orig")).mean(),
            s_H=ref("s").mean(),F_H=ref("F").mean(),H=h.mean()))
    pool(key,a,h,tables)
    main=None
    for unit,sel in [("all",slice(None)),(units[0],[0]),(units[1],[1])]:
        prefix=dict(**key,unit=unit)
        y=h[:,sel]
        for cfg in CONFIG:
            for s in RULES+["theta"]:
                target=th[:,sel] if s=="theta" else y
                score=a[cfg,s][:,sel]
                x=score-target
                tables["summary"].append(dict(**prefix,config=cfg,score=s,t_mean=score.mean(),
                    h_mean=target.mean(),**stats(x.mean(1),ids),**risk(x)))
            pairs=[("Ratio",s) for s in RULES if s!="Ratio"]+[(s,"Orig") for s in RULES if s not in ("Orig","Ratio")]
            for l,r in pairs:
                v=compare(a[cfg,l][:,sel],a[cfg,r][:,sel],y,ids)
                tables["comparison"].append(dict(**prefix,config=cfg,left=l,right=r,**v))
                if (bank,attr,cfg,l,r,unit)==("cifar10","P","64x3","Ratio","Orig","all"):
                    main=dict(**v,decision=verdict(v))
                    tables["leave_one"].extend(omit(a[cfg,l],a[cfg,r],y,units))
        for m in (32,64):
            cfg2,cfg3=f"{m}x2",f"{m}x3"
            diffs={}
            for s in ("theta","Orig","Ratio"):
                target=th[:,sel] if s=="theta" else y
                left,right=a[cfg3,s][:,sel],a[cfg2,s][:,sel]
                diffs[s]=((left-target)**2-(right-target)**2).mean(1)
                tables["replica"].append(dict(**prefix,m=m,score=s,**compare(left,right,target,ids)))
            if (bank,attr,m)!=("cifar10","P",64):
                continue
            tables["did"].append(dict(**prefix,m=m,**stats(diffs["Ratio"]-diffs["Orig"],ids)))
            tables["cross"].append(dict(**prefix,m=m,**compare(a[cfg3,"Ratio"][:,sel],a[cfg2,"Orig"][:,sel],y,ids)))
    return main
