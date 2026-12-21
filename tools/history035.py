import csv
from pathlib import Path
import numpy as np
rows={}
with Path("reports/034/repeat.csv").open(encoding="utf8",newline="") as fp:
    for x in csv.DictReader(fp):
        if x["bank"]!="cifar10": continue
        key=x["config"],x["attr"]
        buf=rows.setdefault(key,{})
        cell=int(x["unit"]),int(x["b"])
        assert cell not in buf
        buf[cell]=[float(x[k]) for k in ("t","h","floor_count")]
def ci(x):
    return 1e6*np.array([x.mean(),3*x.std(ddof=1)/np.sqrt(x.size)])
for c in ("A","B"):
    terms={}
    for a in ("P","S","E"):
        buf=rows[c,a]
        assert len(buf)==8192
        t,h,count=np.array([[buf[u,b] for b in range(2048)] for u in range(6,10)]).transpose(2,0,1)
        f=count/2000
        e=t-h
        g=f*t
        best=np.mean(e*g)/np.mean(g*g)
        assert (f==f[:1]).all()
        terms[a]=t,e,f[0]
        print(c,a,"relative %, before / after, eta*, gain fraction",
              100*e.mean()/t.mean(),100*(e-.1*g).mean()/t.mean(),
              best,1-(.1/best-1)**2)
    allpairs=[]
    for a,b in [("P","S"),("P","E"),("S","E")]:
        t1,e1,f=terms[a]
        t2,e2,f2=terms[b]
        assert np.array_equal(f,f2)
        t=t1[:,None,:]-t2[None,:,:]
        e=e1[:,None,:]-e2[None,:,:]
        L=np.array([np.mean((e-r*t)**2,axis=(0,1)) for r in (0,.1*f,.01)])
        allpairs.append(L)
        print(c,a,b,100*(1-np.sqrt(L[1].mean()/L[0].mean())),ci(L[1]-L[0]))
    u,cal,fixed=np.mean(allpairs,axis=0)
    print(c,"pooled",np.sqrt([v.mean() for v in (u,cal,fixed)]),
          100*(1-np.sqrt(cal.mean()/u.mean())),ci(cal-u))
