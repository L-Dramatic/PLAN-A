import csv,math
from pathlib import Path
import numpy as np
from model038 import factors,gains,beta
from collections import defaultdict

for i,m in [(19,100),(20,200)]:
    cells=defaultdict(list)
    with Path(f"reports/{i:03d}/repeat.csv").open() as f:
        for t in csv.DictReader(f):
            assert t["valid"]=="1"
            r=int(t["r"])
            n,s,rho,theta,lam,C,H=(float(t[k]) for k in
                ("N","U","rho","theta","lambda","C","R"))
            v,k,_=factors(m,r,n,s,rho,theta,lam/(lam+r),lam)
            assert abs(v["Orig"]-C)<1e-13
            cells[t["method"],r].append([v[name]-H for name in
                ("Orig","Ratio","Num","Med","P99","Skip")])
    for k,a in sorted(cells.items()):
        assert len(a)==400
        rm=np.sqrt((np.array(a)**2).mean(0))
        print(m,k,np.round(rm,8),np.round(100*(1-rm/rm[0]),4))

groups=defaultdict(list)
with open("reports/037/gains.csv") as f:
    for a in csv.DictReader(f):
        groups[a['bank'],int(a['m']),int(a['r'])].append(float(a['chat']))
for (bank,m,r),c in sorted(groups.items()):
    if m>64: continue
    assert len(c)==2048
    h=float(np.mean(c))
    g=gains(m,r,h)[0]
    print(bank,m,r,np.round([h,gains(m,r,0.)[0]/g,1/g,
          1/(1+beta(m,r,h/(1-h)))],7))

import numpy as np,csv
from pathlib import Path
for i in [36,37]:
    path=Path("reports")/f"{i:03d}"
    with (path/"summary.csv").open() as f:
        t={(x["bank"],x["attr"],x["config"]):x for x in csv.DictReader(f)
           if x["unit"]=="all" and x["score"]=="U"}
    a=[]
    for (bank,attr,c),y in t.items():
        if c.endswith("3"):
            x=t[bank,attr,c[:-1]+"2"]
            a.append([float(y[k])-float(x[k]) for k in ("bias2","var")])
    print(i,len(a),sum(u>0 and v<0 for u,v in a))
for bank in ("cifar10","qnli"):
    d=[]
    for p in sorted(path.glob(f"repeat_{bank}_*.csv")):
        with p.open() as f:
            d.append([[float(t[k]) for k in ("U","H","Cal3")]
                      for t in csv.DictReader(f) if t["attr"]=="P"])
    u,h,c=np.array(d).transpose(2,0,1)
    assert u.shape==(6,8192 if bank=="cifar10" else 4096)
    k=(u*h).sum()/(u*u).sum()
    ks=(u*h).sum(1)/(u*u).sum(1)
    rm=lambda z:np.sqrt(np.mean((z-h)**2))
    print(bank,k,rm(k*u),rm(c),rm(ks[:,None]*u),
          100*(1-rm(c)/rm(k*u)),100*(rm(c)/rm(ks[:,None]*u)-1))
