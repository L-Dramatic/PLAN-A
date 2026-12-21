"""逐单元先平方。所有风险差均按 b 配对。"""
import numpy as np
from freeze037 import CONFIG,UNITS,B,Q,CHUNK,check
from score037 import RULES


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


def relative(scores,err):
    x,y = scores.mean(1),err.mean(1)
    sx,sy = x.sum(),y.sum()
    if not sx:
        return "NA","NA"
    if (sx==x).any():
        return sy/sx,"NA"
    leave = (sy-y)/(sx-x)
    return sy/sx,np.sqrt(len(x)-1)*leave.std()


def risk(err):
    bias = (err.mean(0)**2).mean()
    var = err.var(0).mean()
    mse = (err**2).mean()
    check(abs(bias+var-mse)<1e-13,"risk")
    return dict(bias2=bias,var=var,mse=mse,rmse=np.sqrt(mse))


def verdict(pair):
    if not pair:
        return "incomplete"
    return "confirm" if pair["lower"]>0 else "refute" if pair["upper"]<0 else "insufficient"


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


def ranks(bank,values):
    return [dict(bank=bank,model=k,mae_pp=v,rank=ranking(values,v)) for k,v in values.items()]


def ranking(values,v):
    return 1+sum(int(z<v) for z in values.values() if z!="NA") if v!="NA" else "NA"


def analyze(bank,attr,records,forecast):
    ids=np.arange(B)
    units=UNITS[bank]
    tables={k:[] for k in ("summary","comparison","replica","did","leave_one","bias","mae")}
    check(len(records)==len(CONFIG)*B*len(units),"coverage")
    arrays,floors={},{}
    h=None
    for cfg in CONFIG:
        group=sorted((x for x in records if x["config"]==cfg),key=lambda x:(x["b"],x["unit"]))
        check([(x["b"],x["unit"]) for x in group]==[(b,u) for b in ids for u in units],"keys")
        def col(k):
            return np.array([x[k] for x in group]).reshape(B,len(units))
        check(h is None or np.array_equal(h,col("H")),"H")
        h=col("H")
        f=col("floor_count")
        check((f==f[:,:1]).all(),"floor")
        floors[cfg]=f[:,0].mean()/Q
        for name in RULES:
            arrays[cfg,name]=col(name)
    main=None
    for label,ix in [("all",slice(None))]+[(u,[i]) for i,u in enumerate(units)]:
        key=dict(bank=bank,attr=attr,unit=label)
        ref=h[:,ix]
        def score(cfg,s):
            return arrays[cfg,s][:,ix]
        def pair(l,s,r,t):
            return compare(score(l,s),score(r,t),ref,ids)
        for (cfg,s),arr in arrays.items():
            a=arr[:,ix]
            x=a-ref
            rel,se=relative(a,x)
            tables["summary"].append(dict(**key,config=cfg,score=s,t_mean=a.mean(),h_mean=ref.mean(),
                floor=floors[cfg],**stats(x.mean(1),ids),**risk(x),rel=rel,jack_se=se))
        if label=="all":
            for cfg in CONFIG:
                pairs=[(cfg,s,cfg,"U") for s in RULES if s!="U"]
                pairs+=[(cfg,"Cal3",cfg,s) for s in RULES if s not in ("U","Cal3")]
                if cfg=="64x3":
                    pairs+=[(cfg,s,c,t) for s in RULES for c,t in
                           [("64x2","U"),(cfg,"U"),(cfg,"P99")]]
                for l,s,r,t in dict.fromkeys(pairs):
                    tables["comparison"].append(dict(**key,left_cfg=l,left=s,right_cfg=r,right=t,**pair(l,s,r,t)))
        for m in (32,64,128):
            l,r=f"{m}x3",f"{m}x2"
            diff={}
            for s in RULES:
                p=pair(l,s,r,s)
                tables["replica"].append(dict(**key,m=m,score=s,floor2=floors[r],floor3=floors[l],**p))
                if s in ("GCal","U"):
                    diff[s]=((score(l,s)-ref)**2-(score(r,s)-ref)**2).mean(1)
                if (bank,attr,label,m,s)!=("cifar10","P","all",64,"U"):
                    continue
                main=dict(decision=verdict(p),**p)
                for kind,seq in (("block",range(B//CHUNK)),("unit",units)):
                    for j in seq:
                        keep=ids[ids//CHUNK!=j] if kind=="block" else ids
                        cols=np.array(units)!=j if kind=="unit" else slice(None)
                        y,x,z=[v[keep][:,cols] for v in (score(l,s),score(r,s),ref)]
                        d=compare(y,x,z,keep)
                        tables["leave_one"].append(dict(kind=kind,omitted=j,**d,decision=verdict(d),
                            sign_change=int(np.sign(d["delta"])!=np.sign(p["delta"])),
                            decision_change=int(verdict(d)!=verdict(p))))
            tables["did"].append(dict(**key,m=m,**stats(diff["GCal"]-diff["U"],ids)))
    if attr=="P":
        values={k:[] for k in ("L","N","D","S","zero")}
        for cfg in CONFIG:
            a=arrays[cfg,"U"]
            obs,se=relative(a,a-h)
            pred=dict(forecast["points"][bank][cfg],zero=0.)
            errs={k:100*obs-v if obs!="NA" else "NA" for k,v in pred.items()}
            dist={k:abs(v) if v!="NA" else "NA" for k,v in errs.items()}
            for k,v in pred.items():
                tables["bias"].append(dict(bank=bank,config=cfg,model=k,pred_pct=v,
                    obs_pct=100*obs if obs!="NA" else "NA",se_pp=100*se if se!="NA" else "NA",
                    error_pp=errs[k],abs_pp=dist[k],rank=ranking(dist,dist[k])))
                if dist[k]!="NA":
                    values[k].append(dist[k])
        tables["mae"]=ranks(bank,{k:np.mean(v) if len(v)==6 else "NA" for k,v in values.items()})
    return tables,main
