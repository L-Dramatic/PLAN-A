"""025 验收。只用非正式参数。"""
import numpy as np

from sim025 import common, draw, project, require, score

M,T,NOISE = 31,.33,.8


def direct(r,lam,n,seed,check=False):
    rng = np.random.default_rng(seed)
    X,F = rng.normal(size=(2,n,M))
    Y = T*X+np.sqrt(1-T*T)*F
    readings = Y[:,:,None]+np.sqrt(lam)*rng.normal(size=(n,M,r))
    Z = readings.mean(2)
    A = X.var(1,ddof=1)
    V = Z.var(1,ddof=1)
    H = readings.var(2,ddof=1).mean(1) if lam else np.zeros(n)
    x,z = (a-a.mean(1,keepdims=True) for a in (X,Z))
    B = (x*z).sum(1)/(M-1)
    raw = np.clip((B/np.sqrt(A*V))*np.sqrt(V/np.maximum(V-H/r,V/4)),-1,1)
    err = {}
    if check:
        L = (x*x).sum(1)
        direction = x/np.sqrt(L[:,None])
        residual = (z-T*x)/np.sqrt(1-T*T+lam/r)
        G = (direction*residual).sum(1)
        U = ((residual-G[:,None]*direction)**2).sum(1)
        K = ((readings-Z[:,:,None])**2).sum((1,2))/lam if lam else np.zeros(n)
        back = project(M,T,lam,r,L,G,U,K)
        values = score(*back,M,r)[0]
        for name,a,b in zip("ABVHT",(*back,values["T"]),(A,B,V,H,raw),strict=True):
            err[name] = float(np.max(abs(a-b)))
        require(max(err.values())<=1e-11,"raw reconstruction")
        if not lam:
            require(np.allclose(raw,B/np.sqrt(A*V),atol=1e-11,rtol=0),"zero")
    return (A,B,V,H,raw),err


def describe(data):
    result = {}
    for k,x in zip("ABVHT",data,strict=True):
        n = len(x)
        v = x.var(ddof=1)
        se = np.sqrt(np.mean(((x-x.mean())**2-v)**2)/n)
        result[k] = dict(mean=float(x.mean()),se=float(np.sqrt(v/n)),var=float(v),var_se=float(se))
    return result


def distribution():
    out = {}
    for r in (5,20):
        part = []
        for b in range(40):
            part.append(direct(r,NOISE,200,[2500,r,b])[0])
        raw = describe([np.concatenate(x) for x in zip(*part)])
        prefix = [2501,r]
        stats = draw(prefix,M,T,NOISE,r,common(prefix,M,8000))
        fast = describe((*stats,score(*stats,M,r)[0]["T"]))
        v = 1+NOISE/r
        truth = dict(A=(1.,2/(M-1)),B=(T,(v+T*T)/(M-1)),
                     V=(v,2*v*v/(M-1)),H=(NOISE,2*NOISE**2/(M*(r-1))))
        standardized = []
        for k,(mean,var) in truth.items():
            for group in (raw,fast):
                z = group[k]
                standardized.extend([abs(z["mean"]-mean)/z["se"],abs(z["var"]-var)/z["var_se"]])
        for key,se in (("mean","se"),("var","var_se")):
            standardized.append(abs(raw["T"][key]-fast["T"][key])/
                                np.hypot(raw["T"][se],fast["T"][se]))
        out[str(r)] = dict(n_each=8000,direct=raw,projected=fast,targets=truth,
                           max_standardized=float(max(standardized)))
    return out
