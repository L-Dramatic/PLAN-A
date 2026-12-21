"""全部评分回读后的策略风险与诊断。"""
import numpy as np

from freeze029 import ATTR,CONFIG,CHUNK,check
from pilot029 import GAPS,SCOPES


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


def truth(xs,y):
    mu = y.mean(0)
    d = mu-mu.mean(0)
    targets,info = {},{}
    for i,x in xs.items():
        a = x-x.mean(0)
        t = (a*d).sum(0)/np.sqrt((a*a).sum(0)*(d*d).sum(0))
        ref = np.array([np.corrcoef(u,v)[0,1] for u,v in zip(x.T,mu.T,strict=True)])
        err = float(abs(t-ref).max())
        check(err<1e-12 and np.isfinite(t).all(),"truth")
        targets[i] = t
        info[i] = dict(mean=float(t.mean()),max_abs=err)
    return targets,info


def pilot_rows(items):
    rows = []
    for b,item in enumerate(items):
        check(b==item["b"],"pilot order")
        for i in SCOPES:
            r = item["rows"][i]
            neg = {"neg_"+k:int(r[k]<0) if r[k]!="NA" else "NA" for k in ("C0","C1","C2","Ap","B")}
            diag = {f"{k}_{j}":v for j,d in enumerate(item["folds"]) for k,v in sorted(d.items())}
            rows.append(dict(b=b,scope=i,**r,**neg,pilot=100,extra=400,
                             scored=450 if r["choice"]=="Ap" else 500,**diag))
    return rows


def compare(group,scope,left,right,a,b):
    d = a-b
    x,y = float(np.sqrt(a.mean())),float(np.sqrt(b.mean()))
    return dict(group=group,scope=scope,left=left,right=right,**interval(d),
        left_rmse=x,right_rmse=y,drop=y-x,pct=100*(1-x/y) if y else "NA",
        win=int((d<0).sum()),loss=int((d>0).sum()),tie=int((d==0).sum()),
        min_b=int(d.argmin()),minimum=float(d.min()),max_b=int(d.argmax()),maximum=float(d.max()))


def weights(g,p):
    a,b = float(g.mean()),float(p.mean())
    root = -b/(a-b) if a!=b else "NA"
    return dict(G=a,P=b,slope=a-b,root=root)


def analysis(blocks,targets,pilot,chunk=CHUNK):
    n = len(pilot)
    check(n%chunk==0 and set(blocks)==set(CONFIG) and list(targets)==list(ATTR),"coverage")
    tables = dict(summary=[],repeat=[],pilot=pilot_rows(pilot),comparison=[],leave_one=[])
    audits,losses,single = {},{},{}
    for c,(m,r) in CONFIG.items():
        v,items = blocks[c]
        q = len(targets["P"])
        check(v.shape==(n,3,q) and np.isfinite(v).all() and
              [item["b"] for item in items]==list(range(n)),"scores")
        audits[c] = [items[0]["audit"],items[-1]["audit"]]
        z = {}
        for j,i in enumerate(ATTR):
            e = v[:,j]-targets[i]
            z[i] = e.mean(1)
            s = (e*e).mean(1)
            if i=="P":
                single[c] = s
            target = float(targets[i].mean())
            for b,t in enumerate(items):
                tables["repeat"].append(dict(config=c,attr=i,b=b,m=m,r=r,q=q,reads=m*r,
                    score=t["means"][j],target=target,z=float(z[i][b]),single_mse=float(s[b]),
                    distinct=t["distinct"],duplicate=t["duplicate"],repeated=t["repeated"],
                    floor=t["floor"],nonpos=t["nonpos"],clip=t["clip"][i]))
        for key in GAPS:
            z[key] = z[key[0]]-z[key[-1]]
        losses[c] = {i:x*x for i,x in z.items()}
        losses[c]["G"] = np.mean([losses[c][k] for k in GAPS],0)
        losses[c]["ind"] = losses[c]["G"]
    def decision(i):
        return np.array([t["rows"][i]["choice"]=="Ap" for t in pilot])
    a,ap,b = (losses[c] for c in ("A","Ap","B"))
    rules = dict(A={i:a[i] for i in "GP"},B={i:b[i] for i in "GP"},H=dict(G=a["G"],P=b["P"]),J={},V={})
    for i in "GP":
        sel = decision(i)
        rules["J"][i] = np.where(sel,ap[i],b[i])
        rules["V"][i] = np.where(sel,a[i],b[i])
    for name,t in rules.items():
        t["R"] = (t["G"]+t["P"])/2
        for i,v in t.items():
            tables["summary"].append(dict(rule=name,scope=i,n=n,mse=float(v.mean()),rmse=float(np.sqrt(v.mean()))))
    rows = tables["comparison"]
    def put(*args):
        row = compare(*args)
        rows.append(row)
        return row["sign"]
    j = rules["J"]
    lines = {}
    for h in ("A","B","H"):
        lines[h] = weights(j["G"]-rules[h]["G"],j["P"]-rules[h]["P"])
        for i in ("G","P","R"):
            put("strategy",i,"J",h,j[i],rules[h][i])
    for i in ("G","P","R"):
        put("cost",i,"J","V",j[i],rules["V"][i])
        put("decision",i,"V","H",rules["V"][i],rules["H"][i])
    for i in SCOPES:
        if i!="ind":
            put("direct",i,"A","B",a[i],b[i])
        put("candidate",i,"Ap","B",ap[i],b[i])
    alt = np.where(decision("ind"),ap["G"],b["G"])
    put("sharing","G","J","ind",j["G"],alt)
    for k in (min(100,q-1),q):
        w = (q-k)/((q-1)*k)
        put("query",str(k),"A","B",a["P"]+w*(single["A"]-a["P"]),b["P"]+w*(single["B"]-b["P"]))
    verdict = gate([r["sign"] for r in rows if r["group"]=="strategy" and r["scope"]=="R"])
    changes = 0
    for start in range(0,n,chunk):
        sub = [dict(omit=start//chunk,control=h,**interval(np.delete(j["R"]-rules[h]["R"],
               slice(start,start+chunk)))) for h in ("A","B","H")]
        v = gate([t["sign"] for t in sub])
        changes += int(v!=verdict)
        tables["leave_one"].extend(dict(t,verdict=v) for t in sub)
    return dict(verdict=verdict,changes=changes,audits=audits,lines=lines,
                disagree=int((decision("G")!=decision("ind")).sum())),tables
