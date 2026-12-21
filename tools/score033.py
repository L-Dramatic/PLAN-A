"""只对传入的观测评分。没有库访问、抽样或参考接口。"""
import numpy as np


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


def statistics(x,z,h):
    valid(x.shape[1:]==z.shape==h.shape and len(z)>1 and (h>=0).all()
          and all(v.dtype==np.float64 and np.isfinite(v).all() for v in (x,z,h)))
    den = len(z)-1
    dz = z-z.mean(0)
    dx = x-x.mean(1,keepdims=True)
    ax = np.einsum("umq,umq->uq",dx,dx)/den
    v = np.einsum("mq,mq->q",dz,dz)/den
    cov = np.einsum("umq,mq->uq",dx,dz)/den
    valid((ax>0).all() and (v>0).all() and all(np.isfinite(w).all() for w in (v,ax,cov)))
    return ax,v,cov,h.mean(0)


def corrected(stats,c):
    ax,v,cov,s = stats
    valid(c>=0 and np.isfinite(s).all())
    raw = v-c*s
    t = cov/np.sqrt(ax*np.maximum(raw,v/4))
    valid(np.isfinite(t).all())
    return t.clip(-1,1),dict(floor=int((raw<v/4).sum()),nonpos=int((raw<=0).sum()),
                             clip=(abs(t)>1).sum(1).tolist())


def candidate(x,y,R):
    m,r,_ = y.shape
    valid((m,r) in ((250,2),(100,5)) and R>=r)
    st = statistics(x,*observed(y))
    u,ui = corrected(st,1/r)
    f,fi = corrected(st,1/r-1/R)
    return np.stack([u,f]),[ui,fi]


def direct(x,y,cs):
    """端点独立两遍中心化，交换轴的累加顺序，显式计算方差。"""
    m,r,q = y.shape
    z = np.add.reduce(y.transpose(1,0,2),axis=0)/r
    noise = sum(np.sum((y[:,j]-z)**2,axis=0) for j in range(r))/(m*(r-1))
    dz = np.ascontiguousarray(z.T)
    dz -= dz.mean(1,keepdims=True)
    vv = np.sum(dz**2,axis=1)/(m-1)
    out = []
    for v in x:
        dx = np.ascontiguousarray(v.T)
        dx -= dx.mean(1,keepdims=True)
        xx = np.sum(dx**2,axis=1)/(m-1)
        xy = np.sum(dx*dz,axis=1)/(m-1)
        out.append([(xy/np.sqrt(xx)/np.sqrt(np.maximum(vv-c*noise,.25*vv))).clip(-1,1) for c in cs])
    return np.asarray(out).transpose(1,0,2)


def audit(actual,expected):
    valid(actual.shape==expected.shape)
    err = float(np.max(abs(actual-expected)))
    valid(err<=1e-11)
    return err
