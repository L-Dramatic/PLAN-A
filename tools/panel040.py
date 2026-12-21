"""039 原秩核与 reference=True 评分，额外保留内存中的全量三元组。"""
import math
import numpy as np
from source040 import Q,J,Ks,check,fields
from rank040 import ranks,correlate
from score039 import groups,prefix,COUNTS
from appendix040 import curve,predict


def score(xs,ma,ids,reference=True,endpoint=False,cached=None):
    r,m,q=ma.shape
    check(q==Q and ids.shape==(J,Q) and r>1 and m>3 and ma.dtype==np.float64 and
          np.isfinite(ma).all() and xs.shape[1:]==(m,q) and len(xs)>0,"input")
    z=ma.mean(0)
    v=z.var(0,ddof=1)
    s=ma.var(0,ddof=1).mean(0)
    check((v>0).all() and (s>=0).all() and np.isfinite(v+s).all(),"variance")
    yr=ranks(z)
    dz=z-z.mean(0)
    yy=(dz*dz).sum(0)
    amp=np.sqrt(v/np.maximum(v-s/r,v/4))
    w=s/(r*v)
    triples,out,audits=[],[],[]
    scale=None
    for i,x in enumerate(xs):
        xr=ranks(x) if cached is None else cached[i]
        n,tau=correlate(xr,yr)
        dx=x-x.mean(0)
        xx=(dx*dx).sum(0)
        xy=(dx*dz).sum(0)
        check((xx>0).all() and np.isfinite(xx+xy).all(),"X or covariance")
        pq=xy/np.sqrt(xx*yy)
        raw=pq*amp
        tq=raw.clip(-1,1)
        sq=((m+1)*n-3*tau)/(m-2)
        triples.append(np.column_stack((sq,pq,tq)))
        if not reference and not endpoint:
            continue
        means=prefix(np.stack([sq,pq,tq,w]),ids)
        g=groups(m,r,means,reference,scale)
        scale=g.get("scale")
        counts=prefix(np.array([v-s/r<v/4,v-s/r==v/4,abs(raw)>1,xr[2],yr[2],
                                xr[2]>0,yr[2]>0],dtype=np.int32),ids,True)
        g.update(zip(COUNTS,counts.T))
        if endpoint:
            from audit039 import audit
            audits.append(audit(x,ma,z,(xx/(m-1),v,s,xy/(m-1)),xr,yr,
                                n,tau,pq,tq,g,reference,ids))
        out.append(np.stack([g[k] for k in fields(reference)],axis=1))
    return triples,np.stack(out) if out else None,audits



def scalar(z):
    # Independent formula by logarithm-free quotient differentiation.
    n=len(z)
    s,p,t=(math.fsum(col)/n for col in z.T)
    c=math.pi/6
    a=math.sin(c*s)
    b=math.cos(c*s)
    x=t*a/p
    y=math.sqrt(1-x*x)
    grad=[]
    hess=[]
    for u,v,w in z.tolist():
        i,j,k=u-s,v-p,w-t
        d=(k*a+t*b*c*i-x*j)/p
        dd=(2*k*b*c*i-t*a*(c*i)**2-2*d*j)/p
        grad.append(d/(c*y))
        hess.append((dd/y+x*d*d/y**3)/c)
    return math.asin(x)/c,np.array(grad),np.array(hess)


def coefficients(z2,z3,zh,scores,endpoint):
    d=(scores[1]-scores[2])**2-(scores[0]-scores[2])**2
    try:
        v=predict(z2,z3,zh)
    except ValueError as exc:
        if str(exc) not in ("boundary","clip"):
            raise
        return np.array([d,0.,0.,0.,0.,1.]),0.
    err=abs(v[0]-d)
    if endpoint:
        allz=z2,z3,zh
        alt=[scalar(z) for z in allz]
        for z,q,f in zip(allz,alt,scores):
            err=max(err,abs(f-q[0]),*(float(np.max(abs(x-y))) for x,y in zip(curve(z),q)))
        (x,a,l),(y,b,m),(h,g,w)=alt
        vals=np.array([d,np.var(b,ddof=1)-np.var(a,ddof=1),
                       -2*np.cov(b-a,g,ddof=1)[0,1],0.,
                       ((y-h)*math.fsum(m-w)-(x-h)*math.fsum(l-w))/(Q-1)])
        err=max(err,float(abs(v-vals).max()))
        for k in Ks:
            T=(Q-k)/(k*Q)
            check(abs(T-(1/k-1/Q))<1e-15,"sampling factor")
            err=max(err,abs(T*(v[1]+v[2])-T*(np.var(b-g,ddof=1)-np.var(a-g,ddof=1))))
    check(v[3]==0,"reference variance")
    if err>1e-11 or not np.isfinite(v).all():
        # The risk comparison uses direct scores even if the projection fails.
        return np.array([d,0.,0.,0.,0.,2.]),float(err)
    return np.r_[v,0.],float(err)
