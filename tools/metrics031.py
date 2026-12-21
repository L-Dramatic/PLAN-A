"""同步配对。列为同一编号下的三对或单个方法，行才是重抽。"""
import numpy as np
from freeze031 import B,Q,CHUNK,CONFIG,check
from predict031 import ARMS


def stats(z,s=None,k=Q):
    n = len(z)
    check(z.ndim==2 and n>2 and np.isfinite(z).all(),"missing")
    avg = z.mean(0)
    bias2 = np.mean(avg**2)
    centered = np.mean((z-avg)**2,1)
    mse = np.mean(z*z,1)
    if k!=Q:
        alpha = (Q-k)/(k*(Q-1))
        mse = (1-alpha)*mse+alpha*s.mean(1)
    def pack(values,loo):
        return float(values.mean()),loo,values
    result = {"mse":pack(mse,(mse.sum()-mse)/(n-1))}
    if k==Q:
        result["variance"] = pack(centered,(centered.sum()-n/(n-1)*centered)/(n-1))
        check(abs(result["variance"][0]+bias2-result["mse"][0])<1e-13,"decomposition")
    return result


def diff(x,y):
    return tuple(a-b for a,b in zip(x,y,strict=True))


def estimate(stat):
    point,loo,values = stat
    n = len(loo)
    check(np.isfinite(loo).all() and abs(point-values.mean())<1e-13,"paired")
    se = float(np.sqrt(n-1)*loo.std())
    lo,hi = point-3*se,point+3*se
    return dict(n=n,mean=point,se=se,lower=lo,upper=hi,
                sign="negative" if hi<0 else "positive" if lo>0 else "uncertain",
                negative=int((values<0).sum()),positive=int((values>0).sum()),ties=int((values==0).sum()),
                minimum=float(values.min()),min_b=int(values.argmin()),maximum=float(values.max()),max_b=int(values.argmax()))


def verdict(w,l):
    if not w or not l:
        return "incomplete"
    if w["lower"]>0 and l["upper"]<0:
        return "retain"
    if w["upper"]<0 or l["lower"]>0:
        return "stop"
    return "insufficient"


def gate(data,p):
    w,l = [diff(*[stats(data[c,a])["variance"] for c in CONFIG]) for a in ("W","L")]
    j = diff(w,l)
    out = dict(W=estimate(w),L=estimate(l),J=estimate(j),
               loss=estimate(tuple(p*(p-2*x) for x in j)))
    return out,verdict(out["W"],out["L"])


def contrasts():
    for a in ARMS:
        yield a,"A-B",("A",a),("B",a)
    for c in CONFIG:
        for a,b in (("W","L"),("N","W"),("N0","N")):
            yield c,a+"-"+b,(c,a),(c,b)


def analyze(bank,arrays,fc):
    summary,comparison,leave = [],[],[]
    indexes = list(fc["truth"])
    # 逐对误差由评测程序生成。方法对次序始终由每个对象的键固定。
    pairs = sorted(k for k in fc["coeff"] if "-" in k)
    for i in indexes+pairs+["G"]:
        keys = pairs if i=="G" else [i]
        series = {key:np.column_stack([v[j]["z"] for j in keys]) for key,v in arrays.items()}
        for k in ([Q,100] if i in ("P","G") else [Q]):
            group = dict(bank=bank,scope=i,k=k)
            metrics = {}
            for key,v in arrays.items():
                c,a = key
                z = series[key]
                d = v[keys[0]]["D"]
                check(len(z)==B and z.shape[1]==len(keys),"coverage")
                st = metrics[key] = stats(z,np.column_stack([v[j]["s"] for j in keys]),k)
                mse = st["mse"][0]
                full = k==Q
                pred = fc["coeff"][i][c]
                slope = float((d-d.mean())@z[:,0]/np.sum((d-d.mean())**2)) if a=="W" and full and i!="G" else "NA"
                summary.append(dict(**group,config=c,arm=a,n=B,mse=mse,rmse=float(np.sqrt(mse)),
                    variance=st["variance"][0] if full else "NA",
                    bias2=float(np.mean(z.mean(0)**2)) if full else "NA",
                    bias=float(z.mean()) if full and i!="G" else "NA",
                    predicted=pred[a] if full and a in ("W","L") else "NA",
                    beta=pred["beta"] if slope!="NA" else "NA",slope=slope,
                    mean_D=float(d.mean()),var_D=float(d.var())))
            for fixed,contrast,x,y in contrasts():
                for name in metrics[x]:
                    obs = estimate(diff(metrics[x][name],metrics[y][name]))
                    pred = "NA"
                    if name=="variance":
                        if contrast=="A-B" and fixed in ("W","L"):
                            pred = fc["coeff"][i][fixed]
                        elif contrast=="W-L":
                            pred = fc["coeff"][i][fixed]["drop"]
                    comparison.append(dict(**group,held=fixed,contrast=contrast,metric=name,predicted=pred,**obs))
        if i=="P":
            p = fc["coeff"][i]["J"]
            main,result = gate(series,p)
            for name in ("J","loss"):
                comparison.append(dict(bank=bank,scope="P",k=Q,held="P",contrast=name,
                    metric="variance" if name=="J" else "loss",predicted=p if name=="J" else "NA",**main[name]))
            changes = 0
            for omit in range(B//CHUNK):
                keep = np.arange(B)//CHUNK!=omit
                retry,label = gate({k:z[keep] for k,z in series.items() if k[1] in ("W","L")},p)
                changes += int(label!=result)
                for name,row in retry.items():
                    leave.append(dict(bank=bank,omit=omit,stat=name,verdict=label,
                        **{k:row[k] for k in ("n","mean","se","lower","upper","sign")}))
    return summary,comparison,leave,dict(verdict=result,changes=changes,primary=bank=="cifar10",gate=main)
