"""031 全库矩，不接触新流的抽样分数。"""
import json
import time
import tracemalloc
from itertools import combinations
import numpy as np
from forecast030 import influence,unit
from freeze031 import (OUT,ROOT,CONFIG,BANKS,check,confirm,digest,frozen,inputs,
                       moments,read,save,seal)


def coefficients(parts,tau,nu,R):
    a,l,w = parts
    mask = np.eye(R,dtype=bool)
    diag = float(2*np.sum(w[:,mask]**2)/w.size)
    off = float(2*np.sum(w[:,~mask]**2)/w.size)
    eta = float(np.mean(tau*nu))
    count = eta**2/(2*(R-1))
    check(0<=count<=diag+off+1e-14 and abs(w[:,mask].mean()+eta/2)<1e-12
          and abs(w[:,~mask].mean()-eta/(2*(R-1)))<1e-12,"conditional w")
    return dict(C0=float(np.mean(a*a)),C1=float(np.mean(l*l)),C2=diag+off,diag=diag,off=off,
                eta=eta,count=count)


def forecast(c,R,dm):
    out = dict(c,share=c["count"]/c["C2"] if c["C2"] else "NA")
    for config,(m,r) in CONFIG.items():
        beta = -R*c["eta"]/((R-1)*m*r*(r-1)) if c["eta"]!="NA" else "NA"
        W = (r*c["C0"]+c["C1"]+c["C2"]/(r-1))/500
        d = dm[config]
        b2 = c["count"]/(500*(r-1)*d["W"])
        if beta!="NA":
            check(abs(b2-beta**2)<1e-15,"count")
        drop = b2*(d["W"]-d["L"])
        out[config] = dict(beta=beta,beta2=b2,W=W,L=W-drop,drop=drop,zero=0.,
                           fraction=drop/W if W else "NA")
    for arm in ("W","L"):
        out[arm] = out["A"][arm]-out["B"][arm]
    out["J"] = out["W"]-out["L"]
    return out


def population(xs,y):
    R = len(y)
    mu = y.mean(0)
    d,sd = unit(mu)
    eps = (y-mu)/sd
    nu = (eps**2).mean(0)
    parts,tau,cs = {},{},{}
    for i,x in xs.items():
        z,_ = unit(x)
        t = tau[i] = (z*d).mean(0)
        check(np.max(abs(t-[np.corrcoef(u,v)[0,1] for u,v in zip(x.T,mu.T)]))<1e-11,"Pearson")
        parts[i] = influence(z,d,t,eps)
        cs[i] = coefficients(parts[i],t,nu,R)
    pairs = []
    for i,j in combinations(xs,2):
        key = i+"-"+j
        pairs.append(key)
        delta = tuple(a-b for a,b in zip(parts[i],parts[j]))
        cs[key] = coefficients(delta,tau[i]-tau[j],nu,R)
    if len(pairs)==3:
        cs["G"] = {k:float(np.mean([cs[p][k] for p in pairs])) if k!="eta" else "NA"
                   for k in cs[pairs[0]]}
    dm = {c:moments(R,m,r) for c,(m,r) in CONFIG.items()}
    return dict(D=dm,truth={i:float(t.mean()) for i,t in tau.items()},
                coeff={i:forecast(c,R,dm) for i,c in cs.items()}),tau


def compare(bank,result):
    old = json.loads((ROOT/("reports/028" if bank=="cifar10" else "reports/030")/"forecast.json").read_bytes())
    errors = [abs(val-old["truth"][i]["mean"]) for i,val in result["truth"].items()]
    for i,row in result["coeff"].items():
        ref = (old["forecast"] if i=="G" else old["coeff"][i]) if bank=="cifar10" else old["coeff"][i]["risks"]["2000"]
        errors.extend(abs(row["C"+str(k)]-v) for k,v in enumerate(ref["C"]))
        errors.extend([abs(row["A"]["W"]-ref["L2"]),abs(row["B"]["W"]-ref["L5"])])
    check(max(errors)<=1e-11,"legacy")
    return dict(count=len(errors),max_error=max(errors))


def run():
    lock = frozen()
    check(not (OUT/"forecast.json").exists() and not list(OUT.glob("pred*")),"existing")
    start,cpu = time.perf_counter(),time.process_time()
    tracemalloc.start()
    obj = dict(lock=seal(lock),banks={})
    for bank in BANKS:
        xs,y,receipt = inputs(bank,lock)
        result,tau = population(xs,y)
        target = OUT/(bank+"_target.npz")
        with target.open("xb") as f:
            np.savez(f,**tau)
        with np.load(target,allow_pickle=False) as z:
            check(all(np.array_equal(z[k],v) for k,v in tau.items()),"targets")
        obj["banks"][bank] = dict(inputs=seal(receipt),target_sha256=digest(target),
                                   validation=compare(bank,result),**result)
        del xs,y
    obj.update(cpu=time.process_time()-cpu,seconds=time.perf_counter()-start,
               peak_bytes=tracemalloc.get_traced_memory()[1])
    tracemalloc.stop()
    save(OUT/"forecast.json",obj)
    check(read("forecast.json")==obj and digest(OUT/"forecast.json")==seal(obj),"forecast")
    confirm(OUT/"forecast.sha256.json",dict(lock=seal(lock),forecast=seal(obj),
            inputs={k:v["inputs"] for k,v in obj["banks"].items()}))
    print("sealed",seal(obj),[(k,v["validation"]) for k,v in obj["banks"].items()])


if __name__=="__main__":
    run()
