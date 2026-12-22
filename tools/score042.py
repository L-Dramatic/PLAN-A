"""全 30 均值对应一个分数。只在新候选分支算 Plug。"""
import math
import numpy as np
from freeze042 import check
from rank042 import ranks,correlate

def combine(m,s,p,t,w,plug):
    small=abs(p)<=1e-12
    f=np.divide(t,p,out=np.ones_like(t),where=~small)
    x=2*np.sin(np.pi*np.clip(s,-1,1)/6)
    def bridge(z):
        return 6/np.pi*np.arcsin(np.clip(z,-1,1)/2)
    out=dict(s=s,p=p,theta=t,W=w,Orig=bridge(x*f),small=small,rank_clip=abs(s)>1,bridge=abs(x*f)>1)
    if plug:
        c=w*((m-3)/(m-1))
        bad=(c<0)|(c>=1)
        back=bad|small
        v=x/np.sqrt(1-np.where(back,0,c))
        out.update(Plug=np.where(back,out["Orig"],bridge(v)),bad=bad,fallback=back,plug_clip=(abs(v)>1)&~back)
    check(all(np.isfinite(v).all() for v in out.values()),"nonfinite group")
    return out

def direct(x,ma,ix,g,index,plug):
    from _rmse_corrected import _estimate
    from scipy.stats import rankdata
    r,m,_=ma.shape
    a=np.take(x,ix,axis=1)
    y=np.take(ma,ix,axis=2)
    author=_estimate("corrected",a,y)
    err=abs(author-g["Orig"][index])
    check(err<=1e-11,"upstream Orig")
    res=dict(author=float(err),plug=None)
    if plug:
        z=y.mean(axis=0)
        dx=a-a.mean(0)
        dz=z-z.mean(0)
        v=np.sum(dz**2,axis=0)/(m-1)
        s=np.sum((y-z)**2,axis=(0,1))/(m*(r-1))
        w=math.fsum(s/v/r)/len(ix)
        p=math.fsum((dx*dz).sum(0)/np.sqrt((dx**2).sum(0)*(dz**2).sum(0)))/len(ix)
        rx,ry=[rankdata(u,axis=0)-(m+1)/2 for u in (a,z)]
        n=(rx*ry).sum(0)/np.sqrt((rx*rx).sum(0)*(ry*ry).sum(0))
        tau=sum((np.sign(a[i]-a[i+1:])*np.sign(z[i]-z[i+1:])).sum(0) for i in range(m-1))/(m*(m-1)//2)
        sh=math.fsum(((m+1)*n-3*tau)/(m-2))/len(ix)
        c=(m-3)*w/(m-1)
        clip=lambda q:min(1.,max(-1.,q))
        val=author if not 0<=c<1 or abs(p)<=1e-12 else 6/math.pi*math.asin(
            clip(2*math.sin(math.pi*clip(sh)/6)/math.sqrt(1-c))/2)
        res["plug"]=float(abs(val-g["Plug"][index]))
        check(res["plug"]<=1e-11,"scalar Plug")
        for k,vv in (("s",sh),("p",p),("W",w)):
            check(abs(g[k][index]-vv)<=1e-11,"group mean")
    return res

def score(x,ma,q=None,plug=False,audit=False):
    r,m,n=ma.shape
    check(x.shape==(m,n) and x.dtype==ma.dtype==np.float64 and m>2 and r>1,"shape")
    z=ma.mean(0)
    v=z.var(0,ddof=1)
    s=ma.var(0,ddof=1).mean(0)
    check((v>0).all() and np.isfinite(v+s).all(),"variance")
    xr,yr=ranks(x),ranks(z)
    rho,tau=correlate(xr,yr)
    h=((m+1)*rho-3*tau)/(m-2)
    dx,dz=x-x.mean(0),z-z.mean(0)
    p=(dx*dz).sum(0)/np.sqrt((dx**2).sum(0)*(dz**2).sum(0))
    w=s/(r*v)
    raw=p/np.sqrt(np.maximum(1-w,.25))
    theta=raw.clip(-1,1)
    if q is not None:
        check(q.shape==(64,64) and q.min()>=0 and q.max()<n and (np.diff(np.sort(q,axis=1))>0).all(),"queries")
    def reduce(a,counts=False):
        fn=np.sum if counts else np.mean
        t=np.array([fn(a)])
        return np.r_[fn(a[q],axis=1),t] if q is not None else t
    g=combine(m,*(reduce(a) for a in [h,p,theta,w]),plug)
    for k,a in dict(floor=1-w<.25,equal=1-w==.25,clip=abs(raw)>1,
            x_ties=xr[2],y_ties=yr[2],x_tied=xr[2]>0,y_tied=yr[2]>0).items():
        g[k]=reduce(a,True)
    audits={}
    if audit:
        for k,i,ix in [(64,0,q[0]),(2000,-1,np.arange(n))]:
            audits[str(k)]=direct(x,ma,ix,g,i,plug)
    return dict(groups={k:v.tolist() for k,v in g.items()},audit=audits)
