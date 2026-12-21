"""只对传入的观测评分。没有库访问、抽样或参考接口。"""
import numpy as np
from model036 import from_floor, scale_score
from model037 import coefficients,score37

RULES = ("U","C","Step","P99","GCal","Fmean","T_F","T_J","Cal1","Cal3")
from scipy.stats import f as Fdist
from functools import lru_cache


def valid(ok):
    if not ok:
        raise ValueError("invalid observations or variance")


def observed(y):
    m,r,q = y.shape
    valid(r>1 and m>1 and np.isfinite(y).all() and y.dtype==np.float64)
    z = y.mean(1)
    dev = y-z[:,None]
    h = np.einsum("ijk,ijk->ik",dev,dev)/(r-1)
    return z,h


def center(x):
    valid(x.dtype==np.float64 and np.isfinite(x).all())
    dx = x-x.mean(1,keepdims=True)
    ax = np.einsum("umq,umq->uq",dx,dx)/(x.shape[1]-1)
    valid((ax>0).all() and np.isfinite(ax).all())
    return dx,ax


def statistics(x,z,h):
    dx,ax = center(x) if isinstance(x,np.ndarray) else x
    valid(dx.shape[1:]==z.shape==h.shape and len(z)>1 and (h>=0).all()
          and all(v.dtype==np.float64 and np.isfinite(v).all() for v in (z,h)))
    den = len(z)-1
    dz = z-z.mean(0)
    v = np.einsum("mq,mq->q",dz,dz)/den
    cov = np.einsum("umq,mq->uq",dx,dz)/den
    valid((v>0).all() and all(np.isfinite(w).all() for w in (v,cov)))
    return ax,v,cov,h.mean(0)


def corrected(stats,r,cap=2):
    ax,v,cov,s = stats
    valid(r>1 and np.isfinite(s).all() and (s>=0).all())
    raw = v-s/r
    limit = v/cap**2
    t = cov/np.sqrt(ax*np.maximum(raw,limit))
    valid(np.isfinite(t).all())
    return t.clip(-1,1),dict(floor=int((raw<limit).sum()),equal=int((raw==limit).sum()),nonpos=int((raw<=0).sum()),
                             clip=(abs(t)>1).sum(1).tolist()),raw<limit


def candidate(x,y):
    m,r,_ = y.shape
    valid(m in (32,64,128) and r in (2,3))
    z,h = observed(y)
    dz = z-z.mean(0)
    v = np.einsum("mq,mq->q",dz,dz)/(m-1)
    valid((v>0).all() and np.isfinite(v).all() and (h>=0).all())
    ax,cov = [],[]
    # 每次只保留当前单元的 m 行 X，不访问其他配置。
    for a in x:
        valid(a.shape==z.shape and a.dtype==np.float64 and np.isfinite(a).all())
        dx = a-a.mean(0)
        ax.append(np.einsum("mq,mq->q",dx,dx)/(m-1))
        cov.append(np.einsum("mq,mq->q",dx,dz)/(m-1))
    valid(len(ax)>0 and (np.array(ax)>0).all() and np.isfinite(ax).all() and np.isfinite(cov).all())
    st = np.stack(ax),v,np.stack(cov),h.mean(0)
    return reduce(st,m,r),st


@lru_cache(None)
def lookup(m,r,hits,q):
    valid(0<=hits<=q and q>0)
    if hits in (0,q):
        return "NA","NA","zero" if hits==0 else "one"
    p = hits/q
    c = .75/Fdist.isf(p,m*(r-1),m-1)
    valid(np.isfinite(c))
    if not 0<c<1:
        return float(c),"NA","invalid_c"
    pred = from_floor(m,r,p)
    valid(pred is not None and np.isfinite(pred).all() and pred[1]>0)
    return float(c),float(pred[1]),"none"


def calibrate(t,m,r,hits,q):
    c,g,reason = lookup(m,r,hits,q)
    x = t if reason!="none" else t/g
    valid(np.isfinite(x).all())
    return x.clip(-1,1),dict(c=c,G=g,fallback=reason,mean_clip=(abs(x)>1).astype(int).tolist())


def continuous(t,m,r,c):
    valid(np.isfinite(c) and np.isfinite(t).all())
    if not 0<=c<1:
        return t,t,"NA","NA","invalid_c"
    g,j=coefficients(m,r,c)
    valid(np.isfinite([g,j]).all() and g>0)
    a=t/g
    return a,a-j/g*a**3,float(g),float(j),"none"


def reduce(st,m,r):
    _,v,_,s=st
    n,d=m-1,m*(r-1)
    u,info,f=corrected(st,r)
    t=u.mean(1)
    rate=f.mean()
    wm=float((s/(r*v)).mean())
    c=(n-2)/n*wm
    a,b,g,j,reason=continuous(t,m,r,c)
    gc,cal=calibrate(t,m,r,info["floor"],len(f))
    z=s/(r*np.maximum(v-s/r,v/4))
    beta=(.5*z+.75*z*z)/n+.75*z*z/d
    adj=u*(1+(1-u*u)/(2*n))
    tj=adj/(1+beta)
    fm=t*(1+(1-t*t)/(2*n))
    meta=dict(w_mean=wm,chat=c,G=g,J=j,cal_fallback=reason,
              floor_c=cal["c"],floor_G=cal["G"],fallback=cal["fallback"])
    info.update(gc_clip=cal["mean_clip"],tf_clip=(abs(adj)>1).sum(1).tolist(),
                tj_clip=(abs(tj)>1).sum(1).tolist())
    for k,x in zip(("fm_clip","c1_clip","c3_clip"),(fm,a,b)):
        valid(np.isfinite(x).all())
        info[k]=(abs(x)>1).astype(int).tolist()
    values=np.stack([t,(1-.1*rate)*t,.99*t if rate>=.05 else t,.99*t,gc,
                     fm.clip(-1,1),adj.clip(-1,1).mean(1),tj.clip(-1,1).mean(1),
                     a.clip(-1,1),b.clip(-1,1)])
    return values,info,meta


def direct(x,y):
    """独立逐行累加，保持物理项顺序，使大尺度方差也满足绝对容差。"""
    m,r,q=y.shape
    z=sum(y[:,j] for j in range(r))/r
    s=sum(np.sum((y[:,j]-z)**2,axis=0) for j in range(r))/(m*(r-1))
    dz=z-sum(z)/m
    v=sum(row*row for row in dz)/(m-1)
    a,b=[],[]
    for row in x:
        dx=row-sum(row)/m
        a.append(sum(t*t for t in dx)/(m-1))
        b.append(sum(t*u for t,u in zip(dx,dz))/(m-1))
    return np.array(a),v,np.array(b),s


def audit(st,x,y,actual,info,cal=None):
    m,r,q=y.shape
    n=m-1
    alt=direct(x,y)
    err=max(float(abs(i-j).max()) for i,j in zip(alt,st,strict=True))
    a,v,b,s=alt
    raw=v-s/r
    D=np.where(raw<v/4,v/4,raw)
    t=b/np.sqrt(a)/np.sqrt(D)
    u=np.clip(t,-1,1)
    def counts(x):
        return np.count_nonzero(abs(x)>1,axis=-1).tolist()
    hits=int(np.count_nonzero(raw<v/4))
    expected=dict(floor=hits,equal=int(np.count_nonzero(raw==v/4)),
                  nonpos=int(np.count_nonzero(raw<=0)),clip=counts(t))
    integ=0.
    if cal is None:
        err=max(err,float(abs(actual-u).max()))
    else:
        import math
        from audit037 import direct as integral,invert
        w=math.fsum(s/v/r)/q
        c=w*(1-2/n)
        err=max(err,abs(w-cal["w_mean"]),abs(c-cal["chat"]))
        if 0<=c<1:
            g,j=integral(m,r,c)
            integ=max(abs(g-cal["G"]),abs(j-cal["J"]))
            valid(cal["cal_fallback"]=="none")
        else:
            valid(cal["cal_fallback"]=="invalid_c")
        fc=invert(m,r,hits/q) if 0<hits<q else None
        if fc is not None and 0<fc<1:
            fg=integral(m,r,fc)[0]
            integ=max(integ,abs(fc-cal["floor_c"]),abs(fg-cal["floor_G"]))
            valid(cal["fallback"]=="none")
        else:
            fg=1.
            valid(cal["fallback"]==("zero" if not hits else "one" if hits==q else "invalid_c"))
        mean=np.array([math.fsum(z)/q for z in u])
        aa=mean/g if 0<=c<1 else mean
        bb=aa-j/g*aa**3 if 0<=c<1 else aa
        fm=mean+(mean-mean**3)/(2*n)
        tf=u+(u-u**3)/(2*n)
        z=s/D/r
        tj=tf/(1+z/(2*n)+.75*z*z*(1/n+1/(m*r-m)))
        expected.update(tf_clip=counts(tf),tj_clip=counts(tj))
        for key,arr in zip(("fm_clip","gc_clip","c1_clip","c3_clip"),(fm,mean/fg,aa,bb)):
            expected[key]=[int(abs(w)>1) for w in arr]
        control=np.array([mean,mean-mean*hits/(10*q),mean*.99 if hits*20>=q else mean,
                          mean*.99,[scale_score(z,m,r,hits,q) for z in mean],fm.clip(-1,1),
                          tf.clip(-1,1).mean(1),tj.clip(-1,1).mean(1),
                          *np.array([score37(z,m,r,c) for z in mean]).T])
        err=max(err,float(abs(control[[0,1,2,3,5,6,7]]-actual[[0,1,2,3,5,6,7]]).max()))
        integ=max(integ,float(abs(control-actual).max()),
                  float(abs(np.clip([mean/fg,aa,bb],-1,1)-actual[[4,8,9]]).max()))
    valid(expected==info and err<=1e-11 and integ<=1e-9)
    return dict(stats=err,integrated=integ)
