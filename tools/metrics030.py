"""逐 b 评测。预报在全部比较与同步去块中保持不动。"""
from itertools import combinations

import numpy as np

from freeze030 import CONFIG,CHUNK,check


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
    for h in ("h0","h1","h_short","h_scale"):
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


def risk(z,s,k,q):
    alpha = (q-k)/(k*(q-1))
    return (1-alpha)*z*z+alpha*s


def comparison(i,k,x,ra=None,rb=None):
    a,b,drop,pct = ("NA",)*4
    if ra is not None:
        a,b = float(np.sqrt(ra.mean())),float(np.sqrt(rb.mean()))
        drop,pct = b-a,100*(1-a/b) if b else "NA"
    return dict(scope=i,k=k,**interval(x),rmse_A=a,rmse_B=b,drop=drop,pct=pct,
                neg=int((x<0).sum()),pos=int((x>0).sum()),tie=int((x==0).sum()),
                min_b=int(x.argmin()),minimum=float(x.min()),max_b=int(x.argmax()),maximum=float(x.max()))


def analysis(blocks,targets,forecast,chunk=CHUNK):
    tables = {k:[] for k in ("summary","repeat","comparison","pairing","leave_one")}
    ids = list(targets)
    pairs = list(combinations(ids,2))
    gaps = [i+"-"+j for i,j in pairs]
    q = len(targets[ids[0]])
    ks = (min(100,q-1),q)
    fc = forecast["forecast"]
    rec = dict(audits={},verdict="incomplete")
    losses = {}
    if not blocks:
        return rec,tables
    n = len(next(iter(blocks.values()))[0])
    check(n%chunk==0,"blocks")
    for c,(v,items) in blocks.items():
        m,r = CONFIG[c]
        check(v.shape==(n,len(ids),q) and np.isfinite(v).all() and
              [t["b"] for t in items]==list(range(n)),"coverage")
        rec["audits"][c] = [items[0]["audit"],items[-1]["audit"]]
        z = {}
        errors = {i:v[:,j]-targets[i] for j,i in enumerate(ids)}
        for key in ids+gaps:
            if key in ids:
                e = errors[key]
                target = float(targets[key].mean())
                pred = v[:,ids.index(key)].mean(1)
            else:
                i,j = key.split("-")
                e = errors[i]-errors[j]
                target = float(targets[i].mean()-targets[j].mean())
                pred = v[:,ids.index(i)].mean(1)-v[:,ids.index(j)].mean(1)
            z[key] = e.mean(1)
            s = (e*e).mean(1)
            for k in ks:
                losses[c,key,k] = risk(z[key],s,k,q)
            for b,t in enumerate(items):
                tables["repeat"].append(dict(config=c,scope=key,b=b,m=m,r=r,q=q,reads=m*r,
                    score=float(pred[b]),target=target,z=float(z[key][b]),s=float(s[b]),
                    distinct=t["distinct"],duplicate=t["duplicate"],repeated=t["repeated"],
                    floor=t["floor"],nonpos=t["nonpos"],clip=t["clip"].get(key,"NA")))
            if key in gaps:
                x,y = z[i],z[j]
                same = float(losses[c,key,q].mean())
                cov = float(np.cov(x,y,ddof=1)[0,1])
                cross = same+2*cov
                corr = float(np.corrcoef(x,y)[0,1]) if x.std()*y.std()>0 else "NA"
                tables["pairing"].append(dict(config=c,pair=key,n=n,target=target,corr=corr,
                    cov=cov,same=same,cross=cross,reverse=int((pred*target<0).sum()),
                    ties=int((pred==0).sum()),truth_ties=n if not target else 0,
                    min_abs=float(np.min(abs(pred)))))
        if len(gaps)==3:
            for k in ks:
                losses[c,"G",k] = np.mean([losses[c,i,k] for i in gaps],0)
        for key in ids+gaps+(["G"] if len(gaps)==3 else []):
            xs = [z[key]] if key!="G" else [z[i] for i in gaps]
            bias2 = float(np.mean([x.mean()**2 for x in xs]))
            var = float(np.mean([x.var() for x in xs]))
            for k in ks:
                loss = losses[c,key,k]
                mse = float(loss.mean())
                L = forecast["coeff"][key]["risks"][str(k)]["L"+str(r)]
                check(k!=q or abs(mse-var-bias2)<1e-14,"risk")
                tables["summary"].append(dict(config=c,scope=key,k=k,n=n,mse=mse,
                    rmse=float(np.sqrt(mse)),L=L,mse_minus_L=mse-L,
                    bias=float(xs[0].mean()) if k==q and key!="G" else "NA",
                    bias2=bias2 if k==q else "NA",variance=var if k==q else "NA",
                    var_minus_L=var-L if k==q else "NA"))
    if set(blocks)!=set(CONFIG):
        return rec,tables
    for key in ids+gaps+(["G"] if len(gaps)==3 else []):
        for k in ks:
            x,y = losses["A",key,k],losses["B",key,k]
            tables["comparison"].append(comparison(key,k,x-y,x,y))
    if fc is None:
        return rec,tables
    delta = losses["A","G",q]-losses["B","G",q]
    series = tests(delta,fc)
    for i,x in series.items():
        tables["comparison"].append(comparison(i,q,x))
    series["G"] = delta
    verdict,better,_ = decisions(series)
    rec.update(verdict=verdict,better=better,changes=0,config_changes=0,
               errors={k:v-float(delta.mean()) for k,v in fc.items()},
               task_mse={name:float(((losses[a,"G",q]+losses[b,"P",q])/2).mean())
                         for name,a,b in [("A","A","A"),("B","B","B"),("H","A","B")]})
    for start in range(0,n,chunk):
        sub = {i:np.delete(x,slice(start,start+chunk)) for i,x in series.items()}
        v,t,part = decisions(sub)
        rec["changes"] += int(v!=verdict)
        rec["config_changes"] += int(t!=better)
        for key,stat in part.items():
            tables["leave_one"].append(dict(omit=start//chunk,scope=key,verdict=v,better=t,**stat))
    return rec,tables
