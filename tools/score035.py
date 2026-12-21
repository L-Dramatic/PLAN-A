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
    return t.clip(-1,1),dict(floor=int((raw<limit).sum()),nonpos=int((raw<=0).sum()),
                             clip=(abs(t)>1).sum(1).tolist()),raw<limit


def candidate(x,y):
    m,r,_ = y.shape
    valid((m,r) in ((200,2),(250,2),(166,3),(125,4),(100,5)))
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
    u,ui,f = corrected(st,r)
    k,ki,_ = corrected(st,r,1.9)
    return np.concatenate([u,k,f[None]]),[ui,ki]


def direct(x,y,dual=True):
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
        out.append(xy/np.sqrt(xx))
    D = vv-noise/r
    values,meta = [],[]
    for cap in ([2.,1.9] if dual else [2.]):
        floor = vv/(cap*cap)
        score = np.array(out)/np.sqrt(np.maximum(D,floor))
        values.append(score.clip(-1,1))
        meta.append(dict(floor=int(np.count_nonzero(D<floor)),nonpos=int(np.count_nonzero(D<=0)),
                         clip=np.count_nonzero(np.abs(score)>1,axis=1).tolist()))
    if dual:
        return np.concatenate(values+[(D<vv/4)[None]]),meta
    return values[0],meta[0]


def audit(actual,stats,pair):
    expected,meta = pair
    valid(stats==meta and actual.shape==expected.shape)
    err = float(np.max(abs(actual-expected)))
    valid(err<=1e-11)
    return err
