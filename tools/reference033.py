"""所有候选封存后才构造参考。按物理行扣除预留的五份，端点显式双算。"""
import csv
import numpy as np
from freeze033 import ROOT,OUT,B,Q,UNITS,check,confirm,digest,get_plan,inputs,save,seal,unpack
from predict033 import binding,load_seal,phase,sealed
from score033 import observed,statistics,corrected,direct,audit


def prepare(y):
    mu = y.mean(0)
    dev = y-mu
    return mu,dev,dev.sum(0),np.einsum("tmq,tmq->mq",dev,dev)


def complement(cache,first):
    mu,dev,total,squares = cache
    r = len(dev)-5
    removed = dev[first,np.arange(len(mu))[:,None]]
    left = total-removed.sum(1)
    remsq = squares-np.einsum("mtq,mtq->mq",removed,removed)
    return mu+left/r,(remsq-left*left/r)/(r-1)


def explicit(y,first):
    M = first.shape[0]
    remaining = np.ones((M,len(y)),dtype=bool)
    np.put_along_axis(remaining,first,False,axis=1)
    return y.transpose(1,0,2)[remaining].reshape(M,len(y)-5,y.shape[-1])


def global_scores(x,y):
    R = len(y)
    z,h = observed(y.transpose(1,0,2))
    st = statistics(x,z,h)
    g,meta = corrected(st,1/R)
    tau = st[2]/np.sqrt(st[0]*st[1])
    check(np.isfinite(tau).all() and (abs(tau)<=1).all(),"tau")
    return np.stack([g,tau]),meta


def reference(x,y,cache,row,endpoint=None):
    R,M,q = y.shape
    _,first = unpack(row,M)
    fallback = None
    try:
        h,info = corrected(statistics(x,*complement(cache,first)),1/(R-5))
    except (ValueError,FloatingPointError) as exc:
        fallback = type(exc).__name__
        h,info = corrected(statistics(x,*observed(explicit(y,first))),1/(R-5))
    err = None
    if endpoint is not None:
        _,ix = endpoint
        raw = np.stack([y[v[5:],j] for j,v in enumerate(ix)])
        err = audit(h,direct(x,raw,[1/(R-5)])[0])
    return h,dict(b=int(row[0]),stats=info,audit=err,fallback=fallback)


def run_bank(bank,lock):
    candidate = load_seal("candidate",lock)
    check(bank in candidate["done"],"no candidates")
    bind = binding(bank,lock)
    rows,ends = get_plan(bank)
    check(candidate["done"][bank]==sealed("candidate",bind,rows),"candidate drift")
    x,y,_ = inputs(bank,lock)
    path = OUT/(bank+"_global.npy")
    meta = path.with_suffix(".json")
    bind = dict(**bind,candidate=seal(candidate))
    if not meta.exists():
        check(not path.exists(),"partial global")
        values,stats = global_scores(x,y)
        errs = []
        for b in (0,B-1):
            raw = np.stack([y[v,j] for j,v in enumerate(ends[b][1])])
            expected = direct(x,raw,[1/len(y),0])
            errs.append([audit(s,t) for s,t in zip(values,expected,strict=True)])
            del raw
        with (ROOT/"reports/032/repeat.csv").open(encoding="utf8",newline="") as f:
            targets = {(int(r["unit"]),float(r["target"])) for r in csv.DictReader(f) if r["bank"]==bank}
        check(len(targets)==4 and sorted(i for i,_ in targets)==UNITS,"old targets")
        delta = float(max(abs(v.mean()-t) for v,(_,t) in zip(values[1],sorted(targets))))
        check(delta<=1e-11,"tau vs 032")
        with path.open("xb") as f:
            np.save(f,values,allow_pickle=False)
        save(meta,dict(bind=bind,stats=stats,audit=errs,old_tau=delta,digest=digest(path)))
    import json
    info = json.loads(meta.read_bytes())
    check(info["bind"]==bind and digest(path)==info["digest"] and digest(meta)==seal(info),"global")
    values = np.load(path,allow_pickle=False)
    check(values.shape==(2,4,Q) and np.isfinite(values).all(),"global values")
    bind = dict(**bind,global_sha=seal(info))
    cache = prepare(y)
    def one(row):
        return reference(x,y,cache,row,ends.get(int(row[0])))
    receipt = sealed("reference",bind,rows,one)
    check(receipt==sealed("reference",bind,rows),"reread")
    return receipt


if __name__=="__main__":
    phase("reference",run_bank)
