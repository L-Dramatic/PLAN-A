"""在小组损失计算前封存全量预测和隔离的新参考分。"""
import numpy as np
from source040 import (block,load,SIZE,Q,B,J,Ks,CHUNK,CONFIG,REFS,unpack,queries,fields,
                       CHECKS,check)
from freeze040 import phase
from panel040 import score,ranks,coefficients
from reference039 import remaining
from predict039 import select


def forecast(parts,old_a):
    d,s,x,h,c,invalid=parts
    check(h==0,"H variance")
    if invalid:
        return np.zeros((8,11))
    v=s+x+h
    t=(1/np.array(Ks)-1/Q)[:,None]
    return np.column_stack((d+t*[0.,old_a,s,v,v+c],t*[0.,old_a,s,v],d+t*[0.,c]))


def one(x,y,new,row,endpoint,cached,attrs,slopes,old_c,old_h):
    b=int(row[0])
    R,M,_=y.shape
    mask,first=unpack(row,M)
    ids=queries(R,b)
    end=endpoint is not None
    audit={}
    z={}
    f={}
    maxdiff=0.
    def calc(name,xx,ma,ref,old=None,cache=None):
        nonlocal maxdiff
        triple,out,errors=score(xx,ma,ids,reference=ref,endpoint=end,cached=cache)
        if end:
            audit[name]=errors
        cols=fields(ref)
        mat=old if old is not None else out
        z[name]=triple
        f[name]=mat[:,-1,cols.index("Orig")]
        target=mat[:,-1,:3]
        actual=np.stack([v.mean(0) for v in triple])
        maxdiff=max(maxdiff,float(abs(actual-target).max()))
        if old is not None and end:
            maxdiff=max(maxdiff,float(abs(out-old).max()))
            check(np.array_equal(out[...,cols.index("small"):],old[...,cols.index("small"):]),"integer counts")
        check(maxdiff<=1e-11,"components")
        return out
    for name,(m,r) in CONFIG.items():
        xx,ma=select(x,y,mask,first,m,r)
        if end:
            check(np.array_equal(xx,x[:,endpoint[0][:m]]) and
                  np.array_equal(ma,np.stack([y[sorted(endpoint[1][p,:r]),p] for p in mask[:m]],1)),"selection")
        calc(name,xx,ma,False,old_c["out"][name]["vals"])
    rem=remaining(y,first)
    if end:
        for i,ix in enumerate(endpoint[1]):
            check(np.array_equal(rem[:,i],y[sorted(ix[5:]),i]),"complement")
    calc("H0",x,rem,True,old_h["out"]["H"]["vals"],cached)
    panels=[]
    check(new[0]==b,"plan row")
    for name,a in zip(REFS[1:],np.split(new[1:],2)):
        check(len(a)==M-64 and (np.diff(a)>0).all(),"rows")
        if name=="Hout":
            check(not np.intersect1d(mask[:64],a).size and np.array_equal(a,np.sort(mask[64:])),"shared")
        else:
            check(np.array_equal(a,np.sort(np.random.default_rng([40,R,b,0]).permutation(M)[64:])),"rand")
        xx,ma=np.ascontiguousarray(x[:,a]),np.ascontiguousarray(rem[:,a])
        if end:
            check(all(np.array_equal(ma[:,j],y[sorted(endpoint[1][p,5:]),p]) and
                      np.array_equal(xx[:,j],x[:,p]) for j,p in enumerate(a)),"alignment")
        panels.append(calc(name,xx,ma,True))
        del ma,xx
    coeff=np.empty((4,2,3,6))
    pred=np.empty((4,2,3,8,11))
    deriv=0.
    for u in range(4):
        for i,m in enumerate((32,64)):
            for j,h in enumerate(REFS):
                names=[f"{m}x2",f"{m}x3",h]
                c,err=coefficients(*(z[t][u] for t in names),[f[t][u] for t in names],end)
                coeff[u,i,j]=c
                pred[u,i,j]=forecast(c,slopes[attrs[u//2],m])
                deriv=max(deriv,err)
    check(np.all(np.ptp(coeff[:,:,:,1],axis=2)[coeff[:,:,:,5].sum(2)==0]==0),"shared As")
    return np.stack(panels),coeff,pred,dict(b=b,derivative=deriv,means=maxdiff,audit=audit)


def job(bank,plan,lock):
    p,new,ends,_=plan
    x,y=load(bank)
    cached=[ranks(a) for a in x]
    attrs=CHECKS["inputs"][bank]["attrs"]
    slopes={(a,m):lock["slopes"][f"{bank}_{a}_{m}"] for a in attrs for m in (32,64)}
    def run(i):
        ca,h=block(bank,p,i)
        data=[one(x,y,new[b],p[b],ends.get(b),cached,attrs,slopes,ca[b-i],h[b-i]) for b in range(i,i+CHUNK)]
        panels,coeff,pred,checks=zip(*data)
        return dict(reference=np.stack(panels),coeff=np.stack(coeff),pred=np.stack(pred)),list(checks)
    return run


if __name__=="__main__":
    phase("predict",job)
