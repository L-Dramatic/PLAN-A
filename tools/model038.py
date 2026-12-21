import math
from functools import lru_cache
from model037 import coefficients

def clip(a):
    return min(1.,max(-1.,a))

def bridge(s,f):
    p=2*math.sin(math.pi*clip(s)/6)
    return 6/math.pi*math.asin(clip(f*p)/2)

@lru_cache(None)
def gains(m,r,c):
    return coefficients(m,r,c)

def beta(m,r,z):
    return (.5*z+.75*z*z)/(m-1)+.75*z*z/(m*(r-1))

def factors(m,r,nrank,s,rho,theta,chat,lam):
    if not all(math.isfinite(t) for t in (nrank,s,rho,theta,chat)):
        raise ValueError("nonfinite")
    small=abs(rho)<=1e-12
    f=1. if small else theta/rho
    k=dict(Orig=f,Ratio=f,Num=f,Beta=f,Med=f,Plug=f,Ratio3=f)
    bad=not 0<=chat<1
    badlam=lam is None or not math.isfinite(lam) or lam<0
    small3=False
    if not small and not bad:
        g,j=gains(m,r,chat)
        g0,j0=gains(m,r,0.)
        if not g>0 or not g0>0:
            raise ArithmeticError("gain")
        k["Ratio"]=f*g0/g
        k["Num"]=f/g
        k["Beta"]=f/(1+beta(m,r,chat/(1-chat)))
        k["Plug"]=1/math.sqrt(1-chat)
        a=theta/g
        b=rho/g0
        a=clip(a-(j/g)*a**3)
        b=clip(b-(j0/g0)*b**3)
        small3=abs(b)<=1e-12
        if not small3:
            k["Ratio3"]=a/b
    if not small and not badlam:
        k["Med"]=f/(1+beta(m,r,lam/r))
    val={name:bridge(s,p) for name,p in k.items()}
    val["P99"]=.99*val["Orig"]
    val["Skip"]=bridge(nrank,f)
    if not all(math.isfinite(t) for t in (*k.values(),*val.values())):
        raise ArithmeticError("invalid score")
    return val,k,dict(small=small,bad=bad,badlam=badlam,small3=small3)
