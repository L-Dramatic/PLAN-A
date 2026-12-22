"""固定对比。MSE 与预测使用原量纲，b 是唯一的模拟重复。"""
import numpy as np
from freeze042 import check

def decide(a,b):
    if a is None or b is None:
        return "incomplete"
    if a["hi"]<0 and b["lo"]>0:
        return "confirm"
    if a["lo"]>0 or b["hi"]<0:
        return "refute"
    return "insufficient"

def stats(v,ids=None):
    ids=np.arange(len(v)) if ids is None else ids
    x=v[ids]
    n=len(x)
    d=x.mean()
    se=x.std(ddof=1)/np.sqrt(n)
    return dict(n=n,delta=d,mcse=se,lo=d-3*se,hi=d+3*se,negative=(x<0).sum(),positive=(x>0).sum(),
                ties=(x==0).sum(),minimum=x.min(),b_min=ids[x.argmin()],maximum=x.max(),b_max=ids[x.argmax()])

def tables(data,predictions):
    out={k:[] for k in ("summary","mechanism","full","calibration","signs","leave_one","forecast","endpoints")}
    pred={(v["m"],v["k"]):v["pred"] for v in predictions}
    for m in (50,200):
        gaps={}
        for k in (64,2000):
            losses={}
            for rule in ("Orig","Plug"):
                axes=[]
                maes=[]
                for r in (2,3):
                    subset=[v for v in data if (v["m"],v["r"],v["k"])==(m,r,k)]
                    check([v["b"] for v in subset]==list(range(512)),"coverage")
                    e=np.array([z["err_"+rule] for z in subset])
                    maes.append(np.mean([z["abs_"+rule] for z in subset]))
                    l=np.array([z["loss_"+rule] for z in subset])
                    v=64/63*(l-e**2) if k==64 else np.zeros_like(l)
                    losses[rule,r]=l
                    axes.append((l,v,l-v,e))
                (l2,v2,c2,e2),(l3,v3,c3,e3)=axes
                d=l3-l2
                gaps[k,rule]=d
                x,y=np.sqrt(l2.mean()),np.sqrt(l3.mean())
                common=dict(m=m,k=k,rule=rule)
                out["summary"].append(dict(**common,rmse2=x,rmse3=y,mae2=maes[0],mae3=maes[1],
                                           pct=100*(y/x-1) if x else "NA",**stats(d)))
                check(abs(v3-v2+c3-c2-d).max()<1e-11,"Vq+C")
                for term,a,b in (("Vq",v2,v3),("C",c2,c3)):
                    out["mechanism"].append(dict(**common,term=term,r2=a.mean(),r3=b.mean(),**stats(b-a)))
                if k==2000:
                    check(abs(e3.mean()**2-e2.mean()**2+e3.var()-e2.var()-d.mean())<1e-11,"bias+var")
                    for term,a,b in (("mean",e2.mean(),e3.mean()),("squared",e2.mean()**2,e3.mean()**2),
                                     ("variance",e2.var(),e3.var())):
                        out["full"].append(dict(m=m,rule=rule,term=term,r2=a,r3=b,delta=b-a))
            p2,p3=[losses["Plug",r]-losses["Orig",r] for r in (2,3)]
            j=gaps[k,"Orig"]-gaps[k,"Plug"]
            check(abs(j-p2+p3).max()<1e-11,"J")
            for name,a in (("J",j),("P2",p2),("P3",p3)):
                out["calibration"].append(dict(m=m,k=k,term=name,**stats(a)))
        for rule in ("Orig","Plug"):
            a,b=gaps[64,rule],gaps[2000,rule]
            out["endpoints"].append(dict(m=m,rule=rule,**stats(b-a)))
            for s in (-1,0,1):
                for t in (-1,0,1):
                    out["signs"].append(dict(m=m,rule=rule,small=s,full=t,
                        count=((np.sign(a)==s)&(np.sign(b)==t)).sum()))
        x,y=gaps[64,"Orig"],gaps[2000,"Orig"]
        a,b=pred[m,64],pred[m,2000]
        for target,z,v in (("64",x,a),("2000",y,b),("constant64",x,b),("64-2000",x-y,a-b)):
            out["forecast"].append(dict(m=m,target=target,prediction=v,actual=z.mean(),
                                        abs_error=abs(z.mean()-v),**stats(z-v)))
        if m==50:
            for block in range(32):
                ids=np.flatnonzero(np.arange(512)//16!=block)
                l,r=stats(x,ids),stats(y,ids)
                for k,res in ((64,l),(2000,r)):
                    out["leave_one"].append(dict(block=block,k=k,decision=decide(l,r),**res))
    return out


def decisions(t):
    cases={(x["m"],x["k"],x["rule"]):x for x in t["summary"]}
    tests={(x["m"],x["k"],x["term"]):x for x in t["calibration"]}
    verdict=decide(cases[50,64,"Orig"],cases[50,2000,"Orig"])
    return dict(primary=verdict,control=bool(all(cases[200,k,"Orig"]["hi"]<0 for k in (64,2000))),
                changed=sum(x["decision"]!=verdict for x in t["leave_one"] if x["k"]==64),
                calibration=[dict(m=m,k=k,both=bool(tests[m,k,"J"]["lo"]>0 and tests[m,k,"P3"]["hi"]<0),
                                  reversal=bool(cases[m,k,"Orig"]["lo"]>0 and cases[m,k,"Plug"]["hi"]<0))
                             for m in (50,200) for k in (64,2000)])
