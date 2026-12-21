"""所有候选封存后才构造参考。按物理行扣除预留的五份，端点显式双算。"""
import numpy as np
from freeze036 import check,get_plan,inputs,seal,unpack
from predict036 import binding,load_seal,phase,sealed
from score036 import center,statistics,corrected,direct,audit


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


def reference(x,y,cache,row,endpoint=None,centered=None):
    R,M,q = y.shape
    _,first = unpack(row,M)
    h,info,_ = corrected(statistics(x if centered is None else centered,*complement(cache,first)),R-5)
    err = None
    if endpoint is not None:
        _,ix = endpoint
        raw = np.stack([y[v[5:],j] for j,v in enumerate(ix)])
        err = audit(h,info,direct(x,raw,False))
    return h,dict(b=int(row[0]),stats=info,audit=err)


def run_bank(bank,lock):
    candidate = load_seal("candidate",lock)
    check(bank in candidate["done"],"no candidates")
    bind = binding(bank,lock)
    rows,ends = get_plan(bank)
    check(candidate["done"][bank]==sealed("candidate",bind,rows),"candidate drift")
    x,y,_ = inputs(bank,lock)
    bind = dict(**bind,candidate=seal(candidate))
    centered = center(x)
    cache = prepare(y)
    def one(row):
        return reference(x,y,cache,row,ends.get(int(row[0])),centered)
    receipt = sealed("reference",bind,rows,one)
    check(receipt==sealed("reference",bind,rows),"reread")
    return receipt


if __name__=="__main__":
    phase("reference",run_bank)
