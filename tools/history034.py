import csv
import numpy as np
from pathlib import Path
with Path("reports/033/repeat.csv").open(encoding="utf8",newline="") as f:
    rows=list(csv.DictReader(f))
assert len(rows)==16384
for bank in ("cifar10","qnli"):
    a=sorted((x for x in rows if x["bank"]==bank),key=lambda x:(int(x["unit"]),int(x["b"])))
    assert [(int(x["unit"]),int(x["b"])) for x in a]==[(u,b) for u in range(2,6) for b in range(2048)]
    def col(name):
        return np.array([float(x[name]) for x in a]).reshape(4,2048)
    for arm in "AB":
        t,h=col("U"+arm),col("H")
        e=t-h
        f=col("U"+arm+"_floor")/2000
        g=f*t
        E=lambda v: float(v.mean())
        rms=lambda v: E(v**2)**.5
        print(bank,arm,E(f),E(e),rms(e),rms(e-.1*g),rms(e-.01*t),
              E(e*g)/E(g*g) if E(g*g)>0 else "NA")
        for tag,d in [("C",.1*g),("half",.05*g),("fixed",.01*t)]:
            x=((e-d)**2-e**2).mean(0)
            print(tag,100*(1-rms(e-d)/rms(e)),E(x),3*x.std(ddof=1)/2048**.5)
        np.testing.assert_allclose(e,col("UH_"+arm+"_z"),atol=1e-14,rtol=0)
