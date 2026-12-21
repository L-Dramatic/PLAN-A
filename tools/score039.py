"""查询列内秩，组内四个均值，最后才计算倍率与非线性桥。"""
import numpy as np
from scipy import special as sp

from functools import cache
from freeze039 import Ks,Q,J,check
from rank039 import ranks,correlate

RULES=("Orig","Ratio","Plug","P99")
COLS=("s","p","theta","W","F","scale")
FLAGS=("small","rank_clip","bridge_Orig","bad","fallback","bridge_Ratio","bridge_Plug")
COUNTS=("floor","equal","clip","x_ties","y_ties","x_tied","y_tied")
nodes_for=cache(sp.roots_legendre)


def scale39(m,r,chat,order=128):
    # Return G(0)/G(c). Values outside [0,1) use multiplier 1.
    c=np.asarray(chat,dtype=np.float64)
    assert m in (32,64) and r in (2,3) and np.isfinite(c).all()
    n=m-1
    d=m*(r-1)
    out=np.ones_like(c)
    sel=(c>0)&(c<1)
    z=c[sel]
    if not z.size: return out
    a,b=d/2,(n+1)/2
    k=(n-1)/2
    def K(v):
        x=np.minimum(1.,v**-2)
        return (v*sp.betainc(1.5,k,x)+
                n*(1-x)**k/(k*sp.beta(.5,k)))
    nodes,wt=nodes_for(order)
    cut=.75*d/(.75*d+n*z)
    x=cut[:,None]*((nodes+1)/2)
    den=np.exp((a-1)*np.log(x)+(b-1)*np.log1p(-x)-sp.betaln(a,b))
    amp=np.maximum(.25,1-z[:,None]*(n/d)*x/(1-x))**(-.5)
    tot=((den*K(amp))@wt)*cut/2+sp.betaincc(a,b,cut)*K(2.)
    out[sel]=1/(np.sqrt(1-z)*tot)
    return out


def groups(m,r,means,ref=False,scale=None):
    check(np.isfinite(means).all(),"means")
    s,p,t,w=np.asarray(means).T
    c=(m-3)/(m-1)*w
    valid=(c>=0)&(c<1)
    ok=np.abs(p)>1e-12
    f=np.divide(t,p,out=np.ones_like(p),where=ok)
    x=2*np.sin(np.pi*np.clip(s,-1,1)/6)
    def br(a):
        return (6/np.pi)*np.arcsin(.5*np.clip(a*x,-1,1))
    res=dict(s=s,p=p,theta=t,W=w,F=f,Orig=br(f),small=~ok,rank_clip=abs(s)>1,bridge_Orig=abs(f*x)>1)
    if not ref:
        if scale is None:
            scale=scale39(m,r,c)
        g=np.where(ok&valid,f*scale,f)
        h=np.where(ok&valid,1/np.sqrt(1-np.where(valid,c,0)),f)
        res.update(scale=scale,Ratio=br(g),Plug=br(h),P99=.99*res["Orig"],bad=~valid,
                   fallback=~(ok&valid),bridge_Ratio=abs(g*x)>1,bridge_Plug=abs(h*x)>1)
    check(all(np.isfinite(v).all() for v in res.values()),"group")
    return res


def panel39(m,r,means):
    data=groups(m,r,means)
    return {k:data[k] for k in RULES}


def prefix(values,ids,total=False):
    # [columns, queries] -> [7*64+1, columns]
    k=np.array(Ks[:-1])
    part=np.cumsum(values[:,ids[:,:k[-1]]],axis=2)[:,:,k-1].transpose(2,1,0)
    full=values.sum(1) if total else values.mean(1)
    if not total:
        part=part/k[:,None,None]
    return np.vstack((part.reshape(-1,len(values)),full))


def score(xs,ma,ids,reference=False,endpoint=False,cached=None):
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
    out,audits=[],[]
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
    return np.stack(out),audits


def fields(ref):
    return (COLS[:-1]+RULES[:1]+FLAGS[:3] if ref else COLS+RULES+FLAGS)+COUNTS
