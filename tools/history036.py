import csv
from pathlib import Path
import numpy as np
from model036 import prior,from_floor,scale_score

root=Path("reports/035")
grids={"A400":(200,2),"A500":(250,2),"M3":(166,3),"M4":(125,4),"B500":(100,5)}
lam=3.5496710017303186
gh=prior(300,35,lam)[1]
rat={}
for cfg,(m,r) in grids.items():
    with (root/f"repeat_cifar10_{cfg}.csv").open(encoding="utf8",newline="") as f:
        rows=list(csv.DictReader(f))
    for name in ("P","S","E"):
        rec=sorted((x for x in rows if x["attr"]==name),
                   key=lambda x:(int(x["unit"]),int(x["b"])))
        assert [(int(x["unit"]),int(x["b"])) for x in rec]==[(u,b) for u in range(10,14) for b in range(2048)]
        def key(col):
            return np.array([float(x[col]) for x in rec]).reshape(4,2048)
        t,h,j=map(key,("t","h","floor_count"))
        assert (j==j[0]).all()
        if cfg=="A500":
            assert abs(j.mean()/2000-.104691162109375)<1e-14
        new=np.array([scale_score(v,m,r,int(i)) for v,i in zip(t.flat,j.flat)]).reshape(t.shape)
        def rms(x):
            return np.sqrt(np.mean((x-h)**2))
        gain_old=100*(1-rms(t*(1-.1*j/2000))/rms(t))
        gain_new=100*(1-rms(new)/rms(t))
        err=t-h
        rel=err.mean()/t.mean()
        rat[cfg,name]=(rel,(err.sum()-err.sum(0))/(t.sum()-t.sum(0)))
        print(cfg,name,100*rel,100*(1-gh/prior(m,r,lam)[1]),gain_old,gain_new,rms(new))
for name in ("P","S","E"):
    a,x=rat["M3",name]
    b,y=rat["A500",name]
    print(name,"M3-A500 pp and 3SE",100*(a-b),300*np.sqrt(2047)*np.std(x-y))
