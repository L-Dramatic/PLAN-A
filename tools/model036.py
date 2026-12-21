import math
from functools import lru_cache
from scipy import special as sp
from scipy.integrate import quad
from scipy.stats import f as Fdist

def kernel(a,nu):
    b=(nu-1)/2
    v=1/(a*a)
    if v>=1:
        return a
    return (a*sp.betainc(1.5,b,v)
            +nu*math.exp(b*math.log1p(-v)-math.log(b)-sp.betaln(0.5,b)))

@lru_cache(None)
def gain(m,r,c,cap=2.0):
    if not (m>2 and r>1 and 0<=c<1 and cap>1):
        raise ValueError('outside model')
    nu=m-1
    d=m*(r-1)
    chi2=2*math.exp(2*(sp.gammaln((nu+1)/2)-sp.gammaln(nu/2)))
    if c==0:
        return chi2/nu
    a,b=d/2,(nu+1)/2
    lognorm=sp.betaln(a,b)
    k=1-cap**(-2)
    cut=k*d/(k*d+c*nu)
    def integrand(x):
        if not 0<x<1: return 0.
        w=math.exp((a-1)*math.log(x)+(b-1)*math.log1p(-x)-lognorm)
        amp=max(1-c*(nu/d)*x/(1-x),cap**(-2))**(-0.5)
        return w*kernel(amp,nu)
    low,err=quad(integrand,0,cut,points=[min(cut,a/(a+b))],
                 epsabs=2e-12,epsrel=2e-12,limit=180)
    if err>1e-9: raise ArithmeticError('quadrature')
    total=low+sp.betaincc(a,b,cut)*kernel(cap,nu)
    return math.sqrt(1-c)*(chi2/nu)*total

@lru_cache(None)
def from_floor(m,r,p):
    if not 0<p<1: return None
    c=.75/Fdist.isf(p,m*(r-1),m-1)
    if not (0<c<1): return None
    return c,gain(m,r,c)

def prior(m,r,lam,cap=2.0):
    c=lam/(lam+r)
    p=Fdist.sf((1-cap**(-2))/c,m*(r-1),m-1)
    return p,gain(m,r,c,cap)

def scale_score(t,m,r,hits,Q=2000):
    if not 0<=hits<=Q: raise ValueError('floor count')
    raw=from_floor(m,r,hits/Q)
    if raw is None: return t
    return min(1.,max(-1.,t/raw[1]))

if __name__=="__main__":
    p0=0.104691162109375
    c0=from_floor(250,2,p0)[0]
    lam=2*c0/(1-c0)
    gh=prior(300,35,lam)[1]
    print("lambda, GH",lam,gh)
    for m in (40,100,160):
        for r in (2,3):
            p,G=prior(m,r,lam)
            print(m,r,100*p,100*(1-1/G),100*(1-gh/G))
    print("40x2, cap 2.25",100*(1-gh/prior(40,2,lam,2.25)[1]))
