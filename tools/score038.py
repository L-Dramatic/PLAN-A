"""仅接收当档阵列。参考分支只构造原公式。"""
import math
import numpy as np
from freeze038 import check
from rank038 import ranks,correlate
from model038 import factors,gains,bridge,clip


def noise(v,s,r):
    raw=v-s/r
    tiny=abs(raw)<1e-12
    z=s[~tiny]/raw[~tiny]
    lam=float(np.median(z)) if z.size else None
    if lam is not None and not math.isfinite(lam):
        lam=None
    return dict(floor=int((raw<v/4).sum()),equal=int((raw==v/4).sum()),
                nonpos=int((raw<=0).sum()),tiny=int(tiny.sum()),negative=int((z<0).sum()),
                lam=lam if lam is not None else "NA",chat=math.fsum(s/(r*v))/len(v))


def complete(row,reference):
    m,r,p,t=row["m"],row["r"],row["p"],row["theta"]
    s,n=row["s"],row["N"]
    f=1. if abs(p)<=1e-12 else t/p
    row.update(F=f,rank_clip=int(abs(s)>1),small=int(abs(p)<=1e-12))
    if reference:
        val,k=dict(Orig=bridge(s,f)),dict(Orig=f)
    else:
        c=row["chat"]
        g0,j0=gains(m,r,0.)
        g,j=gains(m,r,c) if 0<=c<1 else ("NA","NA")
        check(g=="NA" or (g>0 and math.isfinite(g+j)),"gain")
        row.update(G=g,J=j,G0=g0,J0=j0,clip_num=0,clip_den=0)
        lam=row["lam"]
        val,k,flags=factors(m,r,n,s,p,t,c,None if lam=="NA" else lam)
        row.update({key:int(flag) for key,flag in flags.items()})
        if not flags["small"] and not flags["bad"]:
            a,b=t/g,p/g0
            row.update(clip_num=int(abs(a-j/g*a**3)>1),clip_den=int(abs(b-j0/g0*b**3)>1))
        k["Skip"]=f
    for name,factor in k.items():
        v=2*math.sin(math.pi*clip(n if name=="Skip" else s)/6)*factor
        row["mult_"+name]=factor
        row["bridge_"+name]=int(abs(v)>1)
    row.update(val)
    check(all(x=="NA" or math.isfinite(x) for x in row.values()),"finite")
    return row


def score(xs,ma,reference=False,endpoint=False,cached=None):
    r,m,q=ma.shape
    check(r>1 and m>3 and ma.dtype==np.float64 and np.isfinite(ma).all()
          and xs.shape[1:]==(m,q) and len(xs)>0,"shape or observations")
    z=ma.mean(0)
    v=z.var(0,ddof=1)
    s=ma.var(0,ddof=1).mean(0)
    check((v>0).all() and (s>=0).all() and np.isfinite(v+s).all(),"variance")
    base=noise(v,s,r)
    base["chat"]*=(m-3)/(m-1)
    yr=ranks(z)
    dz=z-z.mean(0)
    yy=(dz*dz).sum(0)
    amp=np.sqrt(v/np.maximum(v-s/r,v/4))
    out,audits=[],[]
    for i,x in enumerate(xs):
        xr=ranks(x) if cached is None else cached[i]
        sp,tau=correlate(xr,yr)
        dx=x-x.mean(0)
        xx=(dx*dx).sum(0)
        xy=(dx*dz).sum(0)
        check((xx>0).all() and np.isfinite(xx+xy).all(),"X or covariance")
        pq=xy/np.sqrt(xx*yy)
        raw=pq*amp
        tq=raw.clip(-1,1)
        n,k=float(sp.mean()),float(tau.mean())
        row=dict(m=m,r=r,N=n,K=k,s=((m+1)*n-3*k)/(m-2),p=float(pq.mean()),
                 theta=float(tq.mean()),clip=int((abs(raw)>1).sum()),**base)
        for key,info in (("x",xr),("y",yr)):
            row[key+"_ties"]=int(info[2].sum())
            row[key+"_tied_queries"]=int(np.count_nonzero(info[2]))
        out.append(complete(row,reference))
        if endpoint:
            from audit038 import audit
            audits.append(audit(x,ma,z,(xx/(m-1),v,s,xy/(m-1)),xr,yr,
                                sp,tau,pq,tq,row,reference))
    return out,audits
