"""所有候选封存后才构造参考。按物理行扣除预留的五份，端点显式双算。"""
import numpy as np
from freeze037 import check,get_plan,inputs,seal,unpack
from predict037 import binding,load_seal,phase,sealed
from score037 import center,statistics,corrected,audit


def prepare(y):
    mu = y.mean(0)
    dev = y-mu
    return mu,dev,dev.sum(0),np.einsum("tmq,tmq->mq",dev,dev),y


def complement(cache,first):
    mu,dev,total,squares,y = cache
    r = len(dev)-5
    removed = dev[first,np.arange(len(mu))[:,None]]
    left = total-removed.sum(1)
    remsq = squares-np.einsum("mtq,mtq->mq",removed,removed)
    # 按副本编号累加剩余项，避免大尺度协方差放大求和顺序的舍入差。
    weights = np.ones((len(mu),len(y)),dtype=np.float64)
    np.put_along_axis(weights,first,0.,axis=1)
    z = np.einsum("tmq,mt->mq",y,weights)/r
    check(abs(z-(mu+left/r)).max()<=1e-11,"mean complement")
    return z,(remsq-left*left/r)/(r-1)


def explicit(y,first):
    M = first.shape[0]
    remaining = np.ones((M,len(y)),dtype=bool)
    np.put_along_axis(remaining,first,False,axis=1)
    return y.transpose(1,0,2)[remaining].reshape(M,len(y)-5,y.shape[-1])


def reference(x,y,cache,row,endpoint=None,centered=None):
    R,M,q = y.shape
    _,first = unpack(row,M)
    st = statistics(x if centered is None else centered,*complement(cache,first))
    h,info,_ = corrected(st,R-5)
    err = None
    if endpoint is not None:
        _,ix = endpoint
        raw = np.stack([y[np.sort(v[5:]),j] for j,v in enumerate(ix)])
        err = audit(st,x,raw,h,info)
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
