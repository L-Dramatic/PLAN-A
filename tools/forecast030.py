"""只枚举总体。没有模拟计划、评分或样本风险输入。"""
import hashlib
from itertools import combinations
import json
import time
import tracemalloc

import numpy as np

from freeze030 import OUT,check,confirm,digest,frozen,load,save,seal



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


def endpoints(a,x,tau,d,eps,nu):
    z = x-tau*d
    l = np.einsum("sq,tsq->st",z,eps)/x.shape[1]
    w = np.stack([((e*tau)@e.T)*(-.5/x.shape[1]) for e in eps.transpose(1,0,2)])
    return dict(full=[float(np.mean(a.mean(1)**2)),float(np.mean(l*l)),float(2*np.mean(w*w))],
                one=[float(np.mean(a*a)),float(np.mean(z*z*nu)),float(.5*np.mean(tau*tau*nu*nu))])


def interpolate(ep,k,q):
    alpha = (q-k)/(k*(q-1))
    c = [(1-alpha)*a+alpha*b for a,b in zip(ep["full"],ep["one"],strict=True)]
    sub,noise = -3*c[0]/500,.75*c[2]/500
    p = (-3*c[0]+.75*c[2])/500
    check(abs(p-risk(c,2)+risk(c,5))<1e-13,"cancellation")
    return dict(C=c,L2=risk(c,2),L5=risk(c,5),p=p,subsets=sub,noise=noise,
                ratio=c[2]/c[0] if c[0] else "NA",direction="A" if p<0 else "B" if p>0 else "tie")


def boundary(lam,tau,r):
    shift = {i:float((v/np.sqrt(np.maximum(1,(1+lam/r)/4))-v).mean()) for i,v in tau.items()}
    for i,j in combinations(tau,2):
        shift[i+"-"+j] = shift[i]-shift[j]
    return dict(q=len(lam),above=int((lam>3*r).sum()),equal=int((lam==3*r).sum()),drift=shift)


def population(xs,y,formal=False):
    mu = y.mean(0)
    q = mu.shape[1]
    d,sd = unit(mu)
    eps = (y-mu)/sd
    nu = (eps*eps).mean(0)
    lam = nu.mean(0)
    parts,tau,truth,cs,x,a = {},{},{},{},{},{}
    for i,v in xs.items():
        x[i],_ = unit(v)
        tau[i] = t = (x[i]*d).mean(0)
        alt = np.array([np.corrcoef(s,b)[0,1] for s,b in zip(v.T,mu.T,strict=True)])
        err = float(np.max(abs(t-alt)))
        check(err<1e-12 and (not formal or i!="P" or abs(t.mean()-.458608081826417)<=1e-11),"target")
        truth[i] = dict(mean=float(t.mean()),max_abs=err,
                        sha256=hashlib.sha256(t.astype("<f8").tobytes()).hexdigest())
        a[i] = x[i]*d-t*(x[i]**2+d**2)/2
        parts[i] = influence(x[i],d,t,eps)
        cs[i] = endpoints(a[i],x[i],t,d,eps,nu)
    pairs = []
    for i,j in combinations(xs,2):
        key = i+"-"+j
        pairs.append(key)
        cs[key] = endpoints(a[i]-a[j],x[i]-x[j],tau[i]-tau[j],d,eps,nu)
        alt = [float(np.mean((s-b)**2)*f) for s,b,f in zip(parts[i],parts[j],(1,1,2))]
        check(np.allclose(alt,cs[key]["full"],atol=1e-14,rtol=1e-12),"pair coefficients")
        cs[key]["pair_max_abs"] = float(np.max(abs(np.subtract(alt,cs[key]["full"]))))
    if len(pairs)==3:
        cs["G"] = {k:np.mean([cs[i][k] for i in pairs],0).tolist() for k in ("one","full")}
    ks = (min(100,q-1),q)
    for ep in cs.values():
        ep["risks"] = {str(k):interpolate(ep,k,q) for k in ks}
    fc = None
    if "G" in cs:
        full = {i:ep["risks"][str(q)] for i,ep in cs.items()}
        fc = dict(p=full["G"]["p"],h0=0.,h1=float(np.mean([full[i]["p"]+full[j]["p"]
                  for i,j in combinations(xs,2)])),h_short=full["G"]["subsets"],h_scale=(2/5-1)*full["G"]["L5"])
    result = dict(truth=truth,coeff=cs,quantiles=[0,.05,.5,.95,.99,1],
                  noise=np.quantile(lam,[0,.05,.5,.95,.99,1]).tolist(),
                  boundary={str(r):boundary(lam,tau,r) for r in (2,5)},forecast=fc)
    return result,tau


def run():
    lock,_ = frozen(with_plan=False)
    path = OUT/"forecast.json"
    check(not path.exists() and not list(OUT.glob("pred*")),"existing forecast or predictions")
    tracemalloc.start()
    start = time.perf_counter()
    cpu = time.process_time()
    xs,y,receipt = load(lock)
    result,tau = population(xs,y,True)
    target = OUT/"target.npz"
    with target.open("xb") as f:
        np.savez(f,**tau)
    with np.load(target,allow_pickle=False) as z:
        check(all(np.array_equal(z[k],v) for k,v in tau.items()),"target")
    obj = dict(lock=seal(lock),inputs=seal(receipt),target_sha256=digest(target),
               cpu=time.process_time()-cpu,seconds=time.perf_counter()-start,peak_bytes=tracemalloc.get_traced_memory()[1],**result)
    tracemalloc.stop()
    save(path,obj)
    confirm(OUT/"forecast.sha256.json",dict(sha256=digest(path),lock=seal(lock),inputs=seal(receipt)))
    check(json.loads(path.read_bytes())==obj and digest(path)==seal(obj),"forecast")
    print(seal(obj),result["forecast"],result["boundary"])


if __name__=="__main__":
    run()
