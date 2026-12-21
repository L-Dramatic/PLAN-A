"""冻结前独立生成 CIFAR 预报，只读 035 锚点表。"""
import csv
import math
import numpy as np
from scipy import special
from freeze030 import ROOT,confirm,digest,seal
from model036 import from_floor,prior,kernel
from audit036 import forecast_check,angle

OUT = ROOT/"runs/report036"


def forecast():
    hits = {}
    with (ROOT/"reports/035/repeat_cifar10_A500.csv").open(encoding="utf8",newline="") as stream:
        for row in csv.DictReader(stream):
            b,f = int(row["b"]),int(row["floor_count"])
            assert hits.setdefault(b,f)==f
    p0 = sum(hits.values())/(2048*2000)
    assert sorted(hits)==list(range(2048)) and p0==.104691162109375
    c0 = from_floor(250,2,p0)[0]
    lam = 2*c0/(1-c0)
    gh = prior(300,35,lam)[1]
    points = {}
    for m,r,a in [(m,r,2.) for m in (40,100,160) for r in (2,3)]+[(40,2,2.25)]:
        p,g = prior(m,r,lam,a)
        tag = f"{m}x{r}" if a==2 else "K225"
        points[tag] = dict(m=m,r=r,reads=m*r,cap=a,c=lam/(lam+r),floor=p,G=g,
                           latent=1-1/g,relative=1-gh/g)
    target = [-1.4062,2.2836,.6585,1.7798,1.0758,1.2769,2.1168]
    assert all(round(100*x["relative"],4)==y for x,y in zip(points.values(),target,strict=True))
    return dict(bank="cifar10",p0=p0,c0=c0,lambda0=lam,given_lambda=3.5496710017303186,
                G_H=gh,points=points)


def simulation(doc):
    seed,size = 36017,262144
    rng = np.random.default_rng(seed)
    results = {}
    for tag,pt in doc["points"].items():
        m,r,c,a = (pt[k] for k in ("m","r","c","cap"))
        n,d = m-1,m*(r-1)
        x = rng.chisquare(n,size)
        w = rng.chisquare(d,size)
        noise = c*(w/d)/(x/n)
        trigger = noise>1-1/a**2
        v = 1/np.sqrt(np.maximum(1-noise,1/a**2))
        z = 1/v**2
        b = (n-1)/2
        K = v*special.betainc(1.5,b,z)+n*(1-z)**b/(b*special.beta(.5,b))
        samples = math.sqrt(1-c)*math.sqrt(2*math.pi)/special.beta(n/2,.5)*np.sqrt(x)*K/n
        def estimate(y,key):
            se = y.std(ddof=1)/math.sqrt(size)
            return dict(mean=y.mean(),mcse=se,z=(y.mean()-pt[key])/se)
        results[tag] = dict(floor=estimate(trigger,"floor"),gain=estimate(samples,"G"))
    return dict(seed=seed,n=size,draws=results)


if __name__=="__main__":
    doc = forecast()
    err = forecast_check(doc)
    angular = max(abs(kernel(v,n)-angle(v,n)) for n in (39,99,159,299) for v in (1.,1.3,1.9,2.,2.25))
    assert angular<1e-9
    OUT.mkdir(exist_ok=True)
    confirm(OUT/"forecast.json",doc)
    confirm(OUT/"forecast.sha256.json",dict(sha256=seal(doc)))
    assert digest(OUT/"forecast.json")==seal(doc)
    verify = dict(integral=err,angular=angular,simulation=simulation(doc))
    confirm(OUT/"theory.json",verify)
    print(seal(doc),verify)
