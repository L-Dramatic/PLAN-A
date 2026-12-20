"""逐查询评分器。输入仅为可观测统计量和样本量。"""
import numpy as np


def score(A,B,V,H,m,r):
    if not (m>2 and r in (5,20) and A.shape==B.shape==V.shape==H.shape and
            all(x.dtype==np.float64 and np.isfinite(x).all() for x in (A,B,V,H)) and
            (A>0).all() and (V>0).all() and (H>=0).all()):
        raise ValueError("invalid statistic")
    raw = V-H/r
    D = np.maximum(raw,V/4)
    uncut = B/np.sqrt(A*D)
    T = np.clip(uncut,-1.,1.)
    values = {"T":T}
    clips = {"T":int(np.count_nonzero(np.abs(uncut)>1))}
    if r==5:
        t = H/(r*D)
        beta = (.5*t+.75*t*t)/(m-1)+.75*t*t/(m*(r-1))
        f = (1-T*T)/(2*(m-1))
        for k,v in (("T_beta",T/(1+beta)),("T_F",T*(1+f)),
                    ("T_J",T*(1+f)/(1+beta)),("T_L",T*(m-2)/(m-1))):
            clips[k] = int(np.count_nonzero(np.abs(v)>1))
            values[k] = np.clip(v,-1.,1.)
    return values,clips,int((raw<V/4).sum()),int((raw<=0).sum())
