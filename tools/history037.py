from pathlib import Path
import numpy as np, csv
from forecast037 import forecast

root=Path("reports/036")
def old(bank,attr,m,r):
    with (root/f"repeat_{bank}_{m}x{r}.csv").open() as f:
        rows=[x for x in csv.DictReader(f) if x["attr"]==attr]
    rows.sort(key=lambda x:(int(x["unit"]),int(x["b"])))
    assert [(int(x["unit"]),int(x["b"])) for x in rows]==[
        (u,b) for u in range(14,18) for b in range(2048)]
    result={k:np.array([float(t[k]) for t in rows]).reshape(4,2048)
            for k in ("U","P99","GCal","h","floor_count")}
    return result

def pair(x,y):
    d=(y*y-x*x).mean(axis=0)
    l=d.mean()
    e=3*d.std(ddof=1)/np.sqrt(d.size)
    B=(y.mean(1)**2-x.mean(1)**2).mean()
    V=(y.var(1)-x.var(1)).mean()
    assert abs(l-(B+V))<1e-15
    return (100*(np.sqrt((y*y).mean()/(x*x).mean())-1),
            *list(1e6*np.array([l,l-e,l+e,B,V])))

for bank in ("cifar10","qnli"):
    errs=[]
    for m in (40,100,160):
        a,b=[old(bank,"P",m,r) for r in (2,3)]
        assert np.array_equal(a["h"],b["h"])
        for r,w in [(2,a),(3,b)]:
            obs=100*(w["U"]-w["h"]).mean()/w["U"].mean()
            errs.append([abs(x-obs) for x in forecast(bank,m,r).values()])
            if bank=="qnli" and m==40:
                assert not w["floor_count"].any()
                t=w["U"]
                y=t*(1+(1-t*t)/(2*(m-1)))
                print("mean adjustment",r,pair(t-w["h"],y-w["h"]))
        if bank=="cifar10":
            for s in ("U","GCal","P99"):
                x,y=[w[s]-w["h"] for w in (a,b)]
                print(bank,m,s,np.round(pair(x,y),5))
                if m==40 and s=="U":
                    x,y=x.mean(0),y.mean(0)
                    assert np.all(y>x) and ((x<0)&(y>0)).sum()==1387
    print("MAE",bank,np.mean(errs,axis=0))

for attr in ("P","S","E"):
    for m in (40,100,160):
        a,b=[old("cifar10",attr,m,r) for r in (2,3)]
        h=a["h"]
        assert np.array_equal(h,b["h"])
        for s in ("U","GCal","P99"):
            x,y=a[s],b[s]
            u=pair(x-h,y-h)
            cov=-2*((y-x)*(h-h.mean(1,keepdims=True))).mean()
            assert abs(u[-1]*1e-6-(y.var(1)-x.var(1)).mean()-cov)<1e-14
            if s!="U" or attr=="E": assert u[0]<0
            print("replay",attr,m,s,"pct, delta, low, high, bias2, var, -2cov",*u,1e6*cov)
