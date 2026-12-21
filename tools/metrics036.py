"""有符号主判与平方损失分开处理。"""
import numpy as np
from freeze036 import CONFIG,UNITS,B,Q,CHUNK,check

SCORES = ["U","C","Step","P99","K19","K225","GCal"]
AXES = dict(replica=("40x2","40x3"),cap=("40x2","K225"),rows=("40x2","160x2"))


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


def verdict(x,y):
    if not x or not y:
        return "incomplete"
    if x["upper"]<0 and y["lower"]>0:
        return "confirm"
    if x["lower"]>0 or y["upper"]<0:
        return "refute"
    return "insufficient"


def direction(left,right,ids):
    x,y = left.mean(1),right.mean(1)
    parts = [stats(z,ids) for z in (x,y,y-x)]
    row = dict(verdict=verdict(*parts[:2]))
    for tag,s in zip(("first","second","diff"),parts):
        row.update({tag+"_"+k:v for k,v in s.items()})
    return row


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


def compare(x,y,h,ids):
    l,r = x-h,y-h
    info = stats((l*l-r*r).mean(1),ids)
    a,b = risk(l),risk(r)
    verdict = "unchanged" if np.array_equal(x,y) else dict(
        negative="improve",positive="harm",uncertain="insufficient")[info["sign"]]
    delta = info.pop("mean")
    return dict(**info,delta=delta,verdict=verdict,
                reduction=100*(1-a["rmse"]/b["rmse"]) if b["rmse"] else "NA",
                d_bias2=a["bias2"]-b["bias2"],d_var=a["var"]-b["var"])


def analyze(bank,attr,records,forecast):
    ids = np.arange(B)
    summary,comparison,directions,omit,mae = [],[],[],[],[]
    check(len(records)==len(CONFIG)*B*4,"missing")
    data = {}
    for cfg in CONFIG:
        group = sorted((x for x in records if x["config"]==cfg),key=lambda x:(x["b"],x["unit"]))
        check([(x["b"],x["unit"]) for x in group]==[(b,u) for b in ids for u in UNITS],"coverage")
        def col(k):
            return np.array([x[k] for x in group]).reshape(B,4)
        scores = {k:col(k) for k in SCORES if k!="K225" or cfg=="40x2"}
        counts = {k:col(k) for k in ("floor_count","clip","k19_floor","k19_clip","mean_clip")}
        if cfg=="40x2":
            counts.update({k:col(k) for k in ("k225_floor","k225_clip")})
        h = col("h")
        if data:
            check(np.array_equal(h,data["40x2"][1]),"reference")
        data[cfg] = scores,h,counts
    main = None
    for label,ix in [("all",slice(None))]+[(u,[i]) for i,u in enumerate(UNITS)]:
        key = dict(bank=bank,attr=attr,unit=label)
        signed,errors = {},{x:[] for x in ("model","zero","one_percent","floor_rule")}
        for cfg,(scores,ref,counts) in data.items():
            h = ref[:,ix]
            for name,value in scores.items():
                t = value[:,ix]
                err = t-h
                rel,jse = relative(t,err)
                row = dict(**key,config=cfg,score=name,t_mean=t.mean(),h_mean=h.mean(),
                           **stats(err.mean(1),ids),rel=rel,jack_se=jse,**risk(err))
                fields = ("floor","clip_rate","mean_clip_rate","pred_floor","pred_latent",
                          "pred_relative","error_pp","abs_error_pp")
                row.update(dict.fromkeys(fields,"NA"))
                if name=="GCal":
                    row["mean_clip_rate"] = counts["mean_clip"][:,ix].mean()
                if name in ("U","K19","K225"):
                    prefix = "" if name=="U" else name.lower()+"_"
                    floors = counts[prefix+"floor" if prefix else "floor_count"]
                    check((floors==floors[:,:1]).all(),"shared f")
                    row.update(floor=floors[:,0].mean()/Q,clip_rate=counts[prefix+"clip"][:,ix].mean()/Q)
                if name in ("U","K225"):
                    tag = cfg if name=="U" else name
                    signed[tag] = err
                    if bank=="cifar10":
                        p = forecast["points"][tag]
                        row.update(pred_floor=p["floor"],pred_latent=p["latent"],pred_relative=p["relative"])
                        if rel!="NA":
                            row.update(error_pp=100*(rel-p["relative"]),abs_error_pp=100*abs(rel-p["relative"]))
                            if name=="U":
                                for baseline,v in zip(errors,[p["relative"],0.,.01,.1*p["floor"]]):
                                    errors[baseline].append(100*abs(rel-v))
                summary.append(row)
            for x,y in [("GCal",k) for k in scores if k!="GCal"]+[("C","U")]:
                comparison.append(dict(**key,config=cfg,left=x,right=y,
                                       **compare(scores[x][:,ix],scores[y][:,ix],h,ids)))
        if bank=="cifar10":
            for model,w in errors.items():
                mae.append(dict(**key,model=model,points=len(w),mae_pp=np.mean(w) if len(w)==6 else "NA"))
        for axis,(left,right) in AXES.items():
            first,second = signed[left],signed[right]
            row = direction(first,second,ids)
            directions.append(dict(**key,axis=axis,**row))
            if (bank,attr,label,axis)!=("cifar10","P","all","replica"):
                continue
            main = row
            for kind,seq in (("block",range(B//CHUNK)),("unit",UNITS)):
                for j in seq:
                    keep = ids[ids//CHUNK!=j] if kind=="block" else ids
                    cols = np.array(UNITS)!=j if kind=="unit" else slice(None)
                    d = direction(first[keep][:,cols],second[keep][:,cols],keep)
                    changes = {s+"_change":int(np.sign(d[s+"_mean"])!=np.sign(row[s+"_mean"]))
                               for s in ("first","second","diff")}
                    omit.append(dict(kind=kind,omitted=j,**d,**changes,
                                     decision_change=int(d["verdict"]!=row["verdict"])))
    return (summary,comparison,directions,omit,mae),main
