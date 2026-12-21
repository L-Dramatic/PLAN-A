"""033 任务书附录原计算。只读取公开表。"""
import csv
import numpy as np
from pathlib import Path

def rows(f):
    with Path(f).open(encoding="utf8",newline="") as fp:
        yield from csv.DictReader(fp)

def risk(x):
    z,s=float(x["z"]),float(x["s"])
    return 1e6*((1-3/1999)*z**2+(3/1999)*s)

for n in (31,32):
    v=np.full((2,1 if n==31 else 4,2048),np.nan)
    D=np.full_like(v,np.nan)
    for x in rows(f"reports/{n:03d}/repeat.csv"):
        if (x["bank"],x["arm"])!=("cifar10","W"): continue
        if n==31 and x["scope"]!="P": continue
        t=("AB".index(x["config"]),0 if n==31 else int(x["unit"])-2,int(x["b"]))
        assert np.isnan(v[t])
        v[t],D[t]=risk(x),int(x["D"])
    assert np.isfinite(v).all() and (D==D[:,:1]).all()
    a,b=v.mean(1)
    rare=D[0,0]<=3
    print(n,rare.sum(),a[rare].mean(),a[~rare].mean(),
          a[rare].sum()/a.sum(),(a<b).sum(),(a-b).mean())

for bank in ("cifar10","qnli"):
    v=np.full((128,3,2),np.nan)
    for x in rows("reports/032/panels.csv"):
        if x["bank"]!=bank: continue
        t=(int(x["h"]),"WLN".index(x["arm"]))
        assert np.isnan(v[t]).all()
        v[t]=float(x["left"]),float(x["right"])
    assert np.isfinite(v).all()
    z=v.reshape(128,6)
    assert ((z==z.min(1)[:,None]).sum(1)==1).all()
    win=z.argmin(1)
    print(bank,(v[:,2]<v[:,1]).sum(0),np.bincount(win,minlength=6),
          np.flatnonzero(win!=4))
    w={}
    for x in rows("reports/032/summary.csv"):
        if (x["bank"],x["unit"],x["k"])!=(bank,"all","500"): continue
        w[x["arm"]+x["config"]]=np.array([float(x[f]) for f in
            ("mean_s","cov","systematic")])*1e6*np.array([1,499,499])/500
    parts=w["WA"]-w["WB"]-w["LA"]+w["LB"]
    print(bank,parts,parts.sum(),parts[1]/parts.sum())
