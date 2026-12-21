"""039 配对统计，所有区间只以外层 b 计。"""
import numpy as np
from freeze039 import B,CHUNK,UNITS,check,Ks,Q
from score039 import RULES


def decide(a,b):
    if not a or not b:
        return "incomplete"
    if a["upper"]<0 and b["lower"]>0:
        return "confirm"
    if a["lower"]>0 or b["upper"]<0:
        return "refute"
    return "insufficient"


def stats(d,ids):
    n=len(d)
    check(n==len(ids)>1 and np.isfinite(d).all(),"pairing")
    avg=float(d.mean())
    se=float(d.std(ddof=1)/np.sqrt(n))
    lo,hi=avg-3*se,avg+3*se
    return dict(n=n,delta=avg,mcse=se,lower=lo,upper=hi,
                sign="negative" if hi<0 else "positive" if lo>0 else "uncertain",
                neg=int((d<0).sum()),pos=int((d>0).sum()),ties=int((d==0).sum()),
                minimum=float(d.min()),min_b=int(ids[d.argmin()]),
                maximum=float(d.max()),max_b=int(ids[d.argmax()]))


def risk(x):
    # [b, unit, (mean error, mean squared error)]
    e,t=x.transpose(2,0,1)
    a=(e.mean(0)**2).mean()
    b=e.var(0).mean()
    c=(t-e*e).mean()
    loss=t.mean()
    check(abs(a+b+c-loss)<1e-13 and c>=-1e-15,"decomposition")
    return dict(bias2=a,between=b,within=c,mse=loss,rmse=np.sqrt(loss),signed=e.mean())


def diff(y,x):
    return (y[:,:,1]-x[:,:,1]).mean(1)


def pair(y,x,ids):
    a,b=risk(y),risk(x)
    s=stats(diff(y,x),ids)
    v="improve" if s["upper"]<0 else "harm" if s["lower"]>0 else "uncertain"
    return dict(**s,rmse_left=a["rmse"],rmse_right=b["rmse"],
                change_pct=100*(a["rmse"]/b["rmse"]-1) if b["rmse"] else "NA",
                verdict="unchanged" if np.array_equal(y,x) else v,
                **{"d_"+k:a[k]-b[k] for k in ("bias2","between","within")})


def primary(data,t):
    units=UNITS["cifar10"]
    ids=np.arange(B)
    results=[]
    for kind,om in [("none",-1)]+[("block",i) for i in range(B//CHUNK)]+[("unit",u) for u in units]:
        take=ids[ids//CHUNK!=om] if kind=="block" else ids
        cols=np.array(units)!=om if kind=="unit" else slice(None)
        vals=[]
        for k in (64,Q):
            y,x=[data[64,k,r,"Orig"][take][:,cols] for r in (3,2)]
            vals.append((pair(y,x,take),diff(y,x)))
        a,b=vals
        row=dict(kind=kind,omitted=om,decision=decide(a[0],b[0]))
        results.append(row["decision"])
        for k,d in zip(("64","2000","2000-64"),(a[0],b[0],stats(b[1]-a[1],take))):
            t["leave_one"].append(dict(**row,k=k,**{key:d[key] for key in stats(a[1],take)}))
    return dict(decision=results[0],changes=sum(d!=results[0] for d in results))


def analyze(bank,attr,rows,t,forecast):
    data={}
    units=UNITS[bank]
    ids=np.arange(B)
    for v in rows:
        for rule in RULES:
            key=v["m"],v["k"],v["r"],rule
            if key not in data:
                data[key]=np.full((B,2,2),np.nan)
            data[key][v["b"],units.index(v["unit"])]=v["err_"+rule],v["loss_"+rule]
    check(len(rows)==32768 and len(data)==128 and all(np.isfinite(x).all() for x in data.values()),"coverage")
    main=primary(data,t) if (bank,attr)==("cifar10","P") else None
    for m in (64,32):
        for unit,cols in zip(["all",*units],(slice(None),[0],[1])):
            def get(k,r,rule):
                return data[m,k,r,rule][:,cols]
            for rule in RULES:
                base=dict(bank=bank,attr=attr,m=m,unit=unit,score=rule)
                full=diff(get(Q,3,rule),get(Q,2,rule))
                curve=[]
                for k in Ks:
                    key=dict(**base,k=k)
                    y,x=get(k,3,rule),get(k,2,rule)
                    d=pair(y,x,ids)
                    curve.append(d)
                    t["summary"].append(dict(**key,**d))
                    for r,a in ((2,x),(3,y)):
                        t["risk"].append(dict(**key,r=r,**risk(a)))
                    if unit!="all":
                        continue
                    inc=stats(diff(y,x)-full,ids)
                    t["increment"].append(dict(**key,**inc))
                    if rule=="Ratio":
                        for r in (2,3):
                            for other in ("Orig","Plug","P99"):
                                t["comparison"].append(dict(**key,left_r=r,right_r=r,right=other,
                                    **pair(get(k,r,rule),get(k,r,other),ids)))
                        t["comparison"].append(dict(**key,left_r=3,right_r=2,right="Orig",
                            **pair(y,get(k,2,"Orig"),ids)))
                if unit=="all":
                    describe(t,base,curve,forecast)
    return main


def describe(t,base,c,forecast):
    crossings=[]
    for k,h,a,b in zip(Ks,Ks[1:],c,c[1:]):
        if a["delta"]*b["delta"]<0:
            crossings.append(f"{k}-{h}"+(" up" if b["delta"]>0 else " down"))
    neg=[k for k,a in zip(Ks,c) if a["upper"]<0]
    last=max(neg,default=None)
    first=next((k for k,a in zip(Ks,c) if last and k>last and a["lower"]>0),None)
    t["crossings"].append(dict(**base,intervals="|".join(crossings) or "NA",
        last_negative=last or "NA",next_positive=first or "NA"))
    if base["score"] not in ("Orig","Ratio"):
        return
    errors=[]
    for k,a in zip(Ks,c):
        p=next(z for z in forecast if z["k"]==k and all(z[u]==v for u,v in base.items() if u!="unit"))
        d=a["delta"]
        err={u:d-p[u] for u in ("pred","constant","ordinary","slope")}
        errors.append(list(err.values()))
        t["forecast"].append(dict(**p,actual=d,**{"err_"+u:v for u,v in err.items()},
            **{"hit_"+u:int(np.sign(d)==np.sign(p[u])) for u in err},
            slope_error=d-c[-1]["delta"]-p["slope"]))
    t["mae"].append(dict(**base,anchor_error=errors[-1][0],
        **dict(zip(err,np.abs(errors[:-1]).mean(0)))))


def transfer(rows,t,source):
    for m in (64,32):
        groups={}
        for row in rows:
            if int(row["m"])==m:
                groups.setdefault((row["bank"],row["attr"],int(row["r"])),[]).append(row)
        for bank,attr in sorted({k[:2] for k in groups}):
            parts=[]
            avgs=[]
            inv=lambda a:2*np.sin(np.pi*a/6)
            for r in (2,3):
                block=groups[bank,attr,r]
                check(len(block)==1024,"history")
                o,l,h,z,w=np.array([[float(v[k]) for k in ("Orig","Ratio","H","theta","theta_H")] for v in block]).T
                x=z-w
                e=inv(o)-inv(h)
                u=e-x
                parts.append(np.array([x*x,2*x*u,u*u,(o-h)**2-e*e,(o-h)**2]).mean(1))
                avgs.append(np.array([o.mean(),l.mean(),inv(o).mean()]))
            d=parts[1]-parts[0]
            check(abs(sum(d[:4])-d[4])<1e-13,"transfer")
            t["transfer"].append(dict(source=source,bank=bank,attr=attr,m=m,
                **dict(zip(("x2","cross","z2","bridge","total"),d)),
                **{k:100*(a/b-1) if b else "NA" for k,a,b in zip(("Orig_pct","Ratio_pct","inverse_pct"),avgs[1],avgs[0])}))
