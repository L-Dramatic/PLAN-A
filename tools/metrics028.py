"""逐 b 评测。预报在全部比较与同步去块中保持不动。"""
from itertools import combinations

import numpy as np

from freeze028 import CONFIG,CHUNK,check


def interval(x):
    n = len(x)
    avg = float(x.mean())
    se = float(x.std(ddof=1)/np.sqrt(n))
    lo,hi = avg-3*se,avg+3*se
    return dict(n=n,mean=avg,se=se,lower=lo,upper=hi,
                sign="negative" if hi<0 else "positive" if lo>0 else "uncertain")


def gate(signs):
    if "positive" in signs:
        return "stop"
    return "retain" if all(s=="negative" for s in signs) else "insufficient"


def tests(delta,fc):
    p = fc["p"]
    out = {}
    for h in ("h0","h1","h2"):
        v = fc[h]
        d = (p-v)*(p+v-2*delta)
        # 直接相减可能严重消去，核对舍入误差按两个平方项的计算尺度计。
        scale = (abs(p)+abs(v)+abs(delta))**2
        check((abs(d-((p-delta)**2-(v-delta)**2))<=32*np.finfo(float).eps*scale).all(),"loss")
        out[h] = d
    out["direction"] = -np.sign(p)*delta
    return out


def decisions(series):
    stats = {k:interval(x) for k,x in series.items()}
    verdict = gate([stats[k]["sign"] for k in ("h0","h1","direction")])
    better = dict(negative="A",positive="B",uncertain="uncertain")[stats["G"]["sign"]]
    return verdict,better,stats


def pairing(x,y,u,v):
    def cross(a,b):
        return float(((a-b)**2).mean()+2*np.cov(a,b,ddof=1)[0,1])
    return np.array([(((x-y)**2+(u-v)**2)/2).mean(),(((x-v)**2+(u-y)**2)/2).mean(),
                     (cross(x,y)+cross(u,v))/2])


def analysis(blocks,targets,forecast,chunk=CHUNK):
    tables = {k:[] for k in ("summary","repeat","comparison","pairing","leave_one")}
    ids = list(targets)
    pairs = list(combinations(ids,2))
    losses,errors,audits = {},{},{}
    n = len(next(iter(blocks.values()))[0])
    check(n%chunk==0,"blocks")
    fc = forecast["forecast"]
    for c,(v,items) in blocks.items():
        m,r = CONFIG[c]
        check(v.shape==(n,len(ids),len(targets[ids[0]])) and np.isfinite(v).all()
              and [t["b"] for t in items]==list(range(n)),"coverage")
        q = v.shape[-1]
        z = errors[c] = {}
        audits[c] = [items[0]["audit"],items[-1]["audit"]]
        for j,i in enumerate(ids):
            target = float(targets[i].mean())
            score = v[:,j].mean(1)
            z[i] = score-target
            single = np.square(v[:,j]-targets[i]).mean(1)
            for b,t in enumerate(items):
                tables["repeat"].append(dict(config=c,attr=i,b=b,m=m,r=r,q=q,reads=m*r,
                    score=float(score[b]),target=target,z=float(z[i][b]),single_mse=float(single[b]),
                    distinct=t["distinct"],duplicate=t["duplicate"],repeated=t["repeated"],
                    floor=t["floor"],nonpos=t["nonpos"],clip=t["clip"][i]))
        for i,j in pairs:
            z[i+"-"+j] = z[i]-z[j]
        losses[c] = {i:x*x for i,x in z.items()}
        if len(ids)==3:
            losses[c]["G"] = np.mean([losses[c][i+"-"+j] for i,j in pairs],0)
        for key,loss in losses[c].items():
            xs = [z[key]] if key!="G" else [z[i+"-"+j] for i,j in pairs]
            bias2 = float(np.mean([x.mean()**2 for x in xs]))
            var = float(np.mean([x.var() for x in xs]))
            mse = float(loss.mean())
            check(abs(mse-var-bias2)<1e-14,"risk")
            L = (fc if key=="G" else forecast["coeff"][key])["L"+str(r)]
            tables["summary"].append(dict(config=c,scope=key,n=n,bias=float(xs[0].mean()) if key!="G" else "NA",
                bias2=bias2,variance=var,mse=mse,rmse=float(np.sqrt(mse)),L=L,var_minus_L=var-L,
                mse_minus_L=mse-L))
    rec = dict(audits=audits,verdict="incomplete",better="incomplete")
    if "B" in blocks and "Bp" in blocks:
        b,u = errors["B"],errors["Bp"]
        values = {i+"-"+j:pairing(b[i],b[j],u[i],u[j]) for i,j in pairs}
        if len(ids)==3:
            values["G"] = np.mean(list(values.values()),0)
        for key,(same,swap,cross) in values.items():
            tables["pairing"].append(dict(scope=key,n=n,same=same,swap=swap,cross=cross,
                same_rmse=np.sqrt(same),swap_rmse=np.sqrt(swap),cross_rmse=np.sqrt(cross),
                copies=same-swap,subsets=swap-cross))
    if not {"A","B"}<=set(blocks) or len(ids)!=3:
        return rec,tables
    a,b = losses["A"],losses["B"]
    series = {i:a[i]-b[i] for i in a}
    delta = series["G"]
    series.update(tests(delta,fc))
    verdict,better,stats = decisions(series)
    rec.update(verdict=verdict,better=better,changes=0,config_changes=0,
               errors={k:fc[k]-float(delta.mean()) for k in ("p","h0","h1","h2")})
    for key,x in series.items():
        ra,rb,drop,pct = ("NA",)*4
        if key in a:
            ra,rb = float(np.sqrt(a[key].mean())),float(np.sqrt(b[key].mean()))
            drop,pct = rb-ra,100*(1-ra/rb) if rb else "NA"
        tables["comparison"].append(dict(scope=key,**stats[key],rmse_A=ra,rmse_B=rb,drop=drop,pct=pct,
            neg=int((x<0).sum()),pos=int((x>0).sum()),tie=int((x==0).sum()),
            min_b=int(x.argmin()),minimum=float(x.min()),max_b=int(x.argmax()),maximum=float(x.max())))
    for start in range(0,n,chunk):
        sub = {i:np.delete(x,slice(start,start+chunk)) for i,x in series.items()
               if i in ("G","h0","h1","direction","h2")}
        v,t,part = decisions(sub)
        rec["changes"] += int(v!=verdict)
        rec["config_changes"] += int(t!=better)
        for key,stat in part.items():
            tables["leave_one"].append(dict(omit=start//chunk,scope=key,verdict=v,better=t,**stat))
    return rec,tables
