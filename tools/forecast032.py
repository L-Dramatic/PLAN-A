"""只用全库矩预报 W 到 L 的差值变化。"""
import time
import tracemalloc
import numpy as np
from freeze032 import (OUT,CONFIG,BANKS,KS,check,confirm,digest,frozen,inputs,
                       moments,read,save,seal)


def square(g,k):
    q = len(g)
    a = (q-k)/(k*(q-1))
    return float((1-a)*g.mean()**2+a*np.mean(g*g))


def population(xs,y,ks=KS):
    R = len(y)
    mu = y.mean(0)
    d = mu-mu.mean(0)
    var = (d*d).mean(0)
    check((var>0).all(),"mu variance")
    lam = y.var(0).mean(0)/var
    check(np.isfinite(lam).all(),"noise")
    dm = {c:moments(R,m,r) for c,(m,r) in CONFIG.items()}
    tau,units = {},{}
    for u,x in xs.items():
        dx = x-x.mean(0)
        vx = (dx*dx).mean(0)
        check((vx>0).all(),"x variance")
        t = (dx*d).mean(0)/np.sqrt(vx*var)
        err = float(np.max(abs(t-[np.corrcoef(a,b)[0,1] for a,b in zip(x.T,mu.T)])))
        check(err<=1e-11,"truth")
        tau[str(u)] = t
        g = t*lam
        terms = {}
        for k in ks:
            U = square(g,k)
            F = {c:(R/((R-1)*m*r*(r-1)))**2*U*(dm[c]["W"]-dm[c]["L"])
                 for c,(m,r) in CONFIG.items()}
            terms[str(k)] = dict(U=U,J=F["A"]-F["B"],**F)
        units[str(u)] = dict(truth=float(t.mean()),err=err,g=float(g.mean()),g2=float(np.mean(g*g)),terms=terms)
    aggregate = {str(k):{name:float(np.mean([v["terms"][str(k)][name] for v in units.values()]))
                          for name in ("U","A","B","J")} for k in ks}
    return dict(D=dm,units=units,pooled=aggregate),tau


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
                                   **result)
        del xs,y
    obj.update(cpu=time.process_time()-cpu,seconds=time.perf_counter()-start,
               peak_bytes=tracemalloc.get_traced_memory()[1])
    tracemalloc.stop()
    save(OUT/"forecast.json",obj)
    check(read("forecast.json")==obj and digest(OUT/"forecast.json")==seal(obj),"forecast")
    confirm(OUT/"forecast.sha256.json",dict(lock=seal(lock),forecast=seal(obj),
            inputs={k:v["inputs"] for k,v in obj["banks"].items()}))
    print("sealed",seal(obj),list(obj["banks"]))


if __name__=="__main__":
    run()
