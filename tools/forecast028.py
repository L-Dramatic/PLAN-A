"""只枚举总体。没有模拟计划、评分或样本风险输入。"""
import hashlib
from itertools import combinations
import json
import time
import tracemalloc

import numpy as np

from freeze028 import OUT,check,confirm,digest,frozen,load,save,seal

EXPECTED = dict(S=.18819836131572765,E=.13901150877908175,P=.2540725087412649)


def unit(v):
    c = v-v.mean(0)
    var = (c*c).mean(0)
    check((var>0).all() and np.isfinite(var).all(),"population variance")
    return c/np.sqrt(var),np.sqrt(var)


def influence(x,d,tau,eps):
    a = (x*d-tau*(x*x+d*d)/2).mean(1)
    l = np.einsum("sq,tsq->st",x-tau*d,eps)/x.shape[1]
    w = np.stack([(e*tau)@e.T for e in eps.transpose(1,0,2)])*(-.5/x.shape[1])
    return a,l,w


def risk(c,r):
    return (r*c[0]+c[1]+c[2]/(r-1))/500


def coeff(a,l,w):
    residual = [abs(float(a.mean())),float(abs(l.mean(1)).max()),
                float(abs(w.mean(1)).max()),float(abs(w.mean(2)).max())]
    check(max(residual)<1e-10,"centering")
    c = [float(np.mean(a*a)),float(np.mean(l*l)),float(2*np.mean(w*w))]
    return dict(C=c,residual=residual,L2=risk(c,2),L5=risk(c,5))


def forecasts(cs):
    names = list("SEP")
    pairs = list(combinations(names,2))
    g = np.mean([cs[i+"-"+j]["C"] for i,j in pairs],0).tolist()
    p = (-3*g[0]+.75*g[2])/500
    check(abs(p-(risk(g,2)-risk(g,5)))<1e-14,"cancellation")
    def change(i):
        return cs[i]["L2"]-cs[i]["L5"]
    h1 = float(np.mean([change(i)+change(j) for i,j in pairs]))
    return dict(C=g,L2=risk(g,2),L5=risk(g,5),p=p,h0=0.,h1=h1,h2=(2/5-1)*2.5226670588675015e-5,
                direction="A" if p<0 else "B" if p>0 else "tie")


def boundary(lam,tau,r):
    t = lam/(3*r)
    bins = [t<.8,(t>=.8)&(t<.95),(.95<=t)&(t<1),t==1,(t>1)&(t<=1.05),
            (t>1.05)&(t<=1.2),t>1.2]
    drift = {i:float((v/np.sqrt(np.maximum(1,(1+lam/r)/4))-v).mean()) for i,v in tau.items()}
    for i,j in combinations(tau,2):
        drift[i+"-"+j] = drift[i]-drift[j]
    return dict(q=len(t),above=int((lam>3*r).sum()),equal=int((lam==3*r).sum()),
                fraction=float((lam>3*r).mean()),bins=[int(b.sum()) for b in bins],drift=drift)


def population(xs,y,formal=False):
    mu = y.mean(0)
    d,sd = unit(mu)
    eps = (y-mu)/sd
    lam = np.einsum("tsq,tsq->q",eps,eps)/(len(y)*len(mu))
    parts,tau,truth,cs = {},{},{},{}
    for i,v in xs.items():
        x,_ = unit(v)
        tau[i] = t = (x*d).mean(0)
        alt = np.array([np.corrcoef(a,b)[0,1] for a,b in zip(v.T,mu.T,strict=True)])
        err = float(np.max(abs(t-alt)))
        check(err<1e-12 and (not formal or abs(t.mean()-EXPECTED[i])<1e-14),"target")
        truth[i] = dict(mean=float(t.mean()),max_abs=err,
                        sha256=hashlib.sha256(t.astype("<f8").tobytes()).hexdigest())
        parts[i] = influence(x,d,t,eps)
        cs[i] = coeff(*parts[i])
    for i,j in combinations(xs,2):
        cs[i+"-"+j] = coeff(*(u-v for u,v in zip(parts[i],parts[j],strict=True)))
    result = dict(truth=truth,coeff=cs,quantiles=[0,.05,.5,.95,.99,1],
                  noise=np.quantile(lam,[0,.05,.5,.95,.99,1]).tolist(),
                  boundary={str(r):boundary(lam,tau,r) for r in (2,5)},
                  forecast=forecasts(cs) if len(xs)==3 else None)
    return result,tau


def run():
    lock,_ = frozen(with_plan=False)
    path = OUT/"forecast.json"
    check(not path.exists() and not list(OUT.glob("pred*")),"existing forecast or predictions")
    tracemalloc.start()
    start = time.perf_counter()
    xs,y,receipt = load(lock)
    result,tau = population(xs,y,True)
    target = OUT/"target.npz"
    with target.open("xb") as f:
        np.savez(f,**tau)
    with np.load(target,allow_pickle=False) as z:
        check(all(np.array_equal(z[k],v) for k,v in tau.items()),"target")
    obj = dict(lock=seal(lock),inputs=seal(receipt),target_sha256=digest(target),
               seconds=time.perf_counter()-start,peak_bytes=tracemalloc.get_traced_memory()[1],**result)
    tracemalloc.stop()
    save(path,obj)
    confirm(OUT/"forecast.sha256.json",dict(sha256=digest(path),lock=seal(lock),inputs=seal(receipt)))
    check(json.loads(path.read_bytes())==obj and digest(path)==seal(obj),"forecast")
    print(seal(obj),result["forecast"],result["boundary"])


if __name__=="__main__":
    run()
