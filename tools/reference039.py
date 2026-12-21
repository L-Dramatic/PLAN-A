"""只在候选封存后从原始副本构造完整 H，逐 b 重算 Y 秩。"""
import numpy as np
from freeze039 import check,inputs,seal,unpack,structure,queries
from predict039 import binding,phase,sealed
from score039 import score
from rank039 import ranks


def remaining(y,first):
    R,M,q=y.shape
    use=np.ones((M,R),dtype=bool)
    np.put_along_axis(use,first,False,axis=1)
    rows,cols=np.nonzero(use)
    check(len(cols)==(R-5)*M,"remaining")
    return np.ascontiguousarray(y[cols.reshape(M,R-5).T,np.arange(M)])


def reference(x,y,row,end,cached):
    R,M,q=y.shape
    mask,first=unpack(row,M)
    counts=structure(mask,first,R)
    ma=remaining(y,first)
    if end is not None:
        for p,order in enumerate(end[1]):
            check(np.array_equal(ma[:,p],y[sorted(order[5:]),p]),"explicit complement")
    vals,audits=score(x,ma,queries(R,int(row[0])),reference=True,endpoint=end is not None,cached=cached)
    return dict(b=int(row[0]),counts=counts,out=dict(H=dict(vals=vals,audits=audits)))


def run(bank,lock,plan,ends,previous):
    x,y,_=inputs(bank,lock)
    cached=[ranks(a) for a in x]
    return sealed("reference",binding(bank,lock,seal(previous)),plan,
                  lambda row:reference(x,y,row,ends.get(int(row[0])),cached))


if __name__=="__main__":
    phase("reference",run,"candidate")
