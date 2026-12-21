"""以 b 为配对单位。解析查询期望与固定查询面板分开统计。"""
import numpy as np
from freeze032 import B,Q,CHUNK,KS,CONFIG,UNITS,check
from predict032 import ARMS

ABSOLUTE = (("LA","WB"),("LA","WA"),("LB","WB"),("NA","LA"),("NB","LB"),("NA","WB"))


def off(z,s,q=Q):
    return (q*z*z-s)/(q-1)


def risk(z,s,k,q=Q):
    a = (q-k)/(k*(q-1))
    v = (1-a)*z**2+a*s
    check(np.max(abs(v-(s/k+(1-1/k)*off(z,s,q))))<1e-14,"risk identity")
    return v


def boundary(one,full,q=Q):
    if one==full==0:
        return "identical"
    if one==0:
        return "at_1"
    if full==0:
        return "at_Q"
    if q*full==one:
        return "parallel"
    x = q*(full-one)/(q*full-one)
    return float(x) if 1<=x<=q and one*full<0 else "none"


def stats(x):
    n = len(x)
    check(x.shape==(n,) and n>=2 and np.isfinite(x).all(),"replicates")
    mu,se = float(x.mean()),float(x.std(ddof=1)/np.sqrt(n))
    lo,hi = mu-3*se,mu+3*se
    return dict(n=n,mean=mu,se=se,lower=lo,upper=hi,
                sign="positive" if lo>0 else "negative" if hi<0 else "uncertain",
                negative=int((x<0).sum()),positive=int((x>0).sum()),ties=int((x==0).sum()),
                minimum=float(x.min()),min_b=int(x.argmin()),maximum=float(x.max()),max_b=int(x.argmax()))


def verdict(w,l):
    if not w or not l:
        return "incomplete"
    if w["lower"]>0 and l["upper"]<0:
        return "retain"
    if w["upper"]<0 or l["lower"]>0:
        return "stop"
    return "insufficient"


def gate(w,l,p,h):
    j = w-l
    data = dict(W=w,L=l,J=j,zero=p*(p-2*j),simple=(p-h)*(p+h-2*j))
    out = {k:stats(v) for k,v in data.items()}
    return out,verdict(out["W"],out["L"])


def matrix(p,q):
    n,k = p.shape
    mat = np.zeros((n,q))
    np.put_along_axis(mat,p,1/k,axis=1)
    check(np.allclose(mat.sum(1),1),"panel size")
    return mat


def fixed(e,mat):
    return np.mean((e@mat.T)**2,axis=1)


def compare(x,y):
    return dict(left=float(x.mean()),right=float(y.mean()),
                reduction=100*(1-float(np.sqrt(x.mean()/y.mean()))) if y.mean()>0 else "NA",
                **stats(x-y))


def analyze(bank,d,fc):
    summary,comparison,leave,panels = [],[],[],[]
    for a in ARMS:
        for h,(x,y) in enumerate(zip(d[a+"A"]["fixed"].T,d[a+"B"]["fixed"].T,strict=True)):
            diff = x-y
            panels.append(dict(bank=bank,h=h,arm=a,total=float(diff.sum()),squares=float(diff@diff),**compare(x,y)))
    axes = [(str(u),[j]) for j,u in enumerate(UNITS)]+[("all",list(range(4)))]
    for name,idx in axes:
        def pooled(x):
            return x[:,idx].mean(1)
        def scalar(x):
            return float(np.mean(x[idx]))
        v = {k:{key:pooled(risk(row["z"],row["s"],k)) for key,row in d.items()} for k in KS}
        for key,row in d.items():
            z,s = row["z"],row["s"]
            check(z.shape==s.shape==(B,4),"unit denominator")
            first,second = z.mean(0),row["mu2"]
            o = off(z,s).mean(0)
            systematic = off(first,second)
            cov = o-systematic
            var,bias2 = z.var(0),first**2
            check(np.max(abs(cov-(Q*var-(s.mean(0)-second))/(Q-1)))<1e-14,"cov")
            for k in KS:
                x = v[k][key]
                summary.append(dict(bank=bank,unit=name,arm=key[0],config=key[1],k=k,n=B,
                    mse=float(x.mean()),rmse=float(np.sqrt(x.mean())),mean_e=scalar(first),
                    mean_mu2=scalar(second),variance=scalar(var),bias2=scalar(bias2),
                    mean_s=scalar(s.mean(0)),mean_o=scalar(o),systematic=scalar(systematic),cov=scalar(cov)))
        for a in ARMS:
            x,y = d[a+"A"],d[a+"B"]
            t = pooled(x["s"]-y["s"])
            f = pooled(x["z"]**2-y["z"]**2)
            root = boundary(t.mean(),f.mean())
            for k in KS:
                comparison.append(dict(bank=bank,unit=name,k=k,kind="delta",contrast=a,root=root,
                    **compare(v[k][a+"A"],v[k][a+"B"])))
        for x,y in ABSOLUTE:
            comparison.append(dict(bank=bank,unit=name,k=500,kind="absolute",contrast=x+"-"+y,root="NA",
                **compare(v[500][x],v[500][y])))
        parts = {}
        for a in ARMS:
            def terms(c):
                row = d[a+c]
                return np.stack([pooled(row["s"])/500,pooled(off(row["z"],row["s"]))*499/500])
            parts[a] = terms("A")-terms("B")
            check(np.max(abs(parts[a].sum(0)-(v[500][a+"A"]-v[500][a+"B"])))<1e-14,"split")
        parts["J"] = parts["W"]-parts["L"]
        for a,x in parts.items():
            for kind,t in zip(("diagonal","cross"),x):
                comparison.append(dict(bank=bank,unit=name,k=500,kind=kind,contrast=a,root="NA",
                    left="NA",right="NA",reduction="NA",**stats(t)))
        def delta(a):
            return v[500][a+"A"]-v[500][a+"B"]
        forecast = fc["pooled"] if name=="all" else fc["units"][name]["terms"]
        p,h = (forecast[k]["J"] for k in ("500","2000"))
        w,l = delta("W"),delta("L")
        check(np.max(abs(parts["J"].sum(0)-(w-l)))<1e-14,"J split")
        main,result = gate(w,l,p,h)
        for kind in ("J","zero","simple"):
            comparison.append(dict(bank=bank,unit=name,k=500,kind="interaction",contrast=kind,root="NA",
                left="NA",right="NA",reduction="NA",**main[kind]))
    changes = 0
    def record(axis,j,out,label):
        for k,row in out.items():
            leave.append(dict(bank=bank,axis=axis,omit=j,stat=k,verdict=label,
                         **{t:row[t] for t in ("n","mean","se","lower","upper","sign")}))
    for j in range(B//CHUNK):
        keep = np.arange(B)//CHUNK!=j
        retry,label = gate(w[keep],l[keep],p,h)
        changes += int(label!=result)
        record("block",j,retry,label)
    for j,u in enumerate(UNITS):
        rem = {}
        for a in ("W","L"):
            def reduced(c):
                row = d[a+c]
                return np.delete(risk(row["z"],row["s"],500),j,axis=1).mean(1)
            rem[a] = stats(reduced("A")-reduced("B"))
        record("unit",u,rem,verdict(rem["W"],rem["L"]))
    return (summary,comparison,leave,panels),dict(primary=bank=="cifar10",verdict=result,changes=changes,gate=main)
