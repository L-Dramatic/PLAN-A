import math
from scipy import special as sp
from scipy.integrate import quad

def kernel37(v,n,k):
    b=(n-1)/2
    x=v**-2
    # k=1,3. n E[z^k clip(vz)] for z the cosine.
    if x>=1: return v if k==1 else 3*v/(n+2)
    tail=n*math.exp(b*math.log1p(-x)-math.log(b)-sp.betaln(.5,b))
    if k==1: return v*sp.betainc(1.5,b,x)+tail
    if k==3: return 3*v*sp.betainc(2.5,b,x)/(n+2)+tail*(1+b*x)/(b+1)
    raise ValueError(k)

def coefficients(m,r,c,cap=2.):
    assert m>3 and r>1 and 0<=c<1 and cap>1
    n=m-1
    d=m*(r-1)
    A=2*math.exp(2*(sp.gammaln((n+1)/2)-sp.gammaln(n/2)))/n
    if c==0: return A,A/(2*(n+2))
    cut=(1-cap**-2)*d/((1-cap**-2)*d+c*n)
    def T(j,k):
        a,b=d/2,(n+j)/2
        z=sp.betaln(a,b)
        def integrand(x):
            if not 0<x<1: return 0.
            w=math.exp((a-1)*math.log(x)+(b-1)*math.log1p(-x)-z)
            v=max(1-c*(n/d)*x/(1-x),cap**-2)**(-.5)
            return w*kernel37(v,n,k)
        I,e=quad(integrand,0,cut,points=[min(cut,a/(a+b))],
                 epsabs=2e-12,epsrel=2e-12,limit=180)
        if e>1e-9: raise ArithmeticError('quadrature')
        return I+sp.betaincc(a,b,cut)*kernel37(cap,n,k)
    a1=T(1,1)
    G=math.sqrt(1-c)*A*a1
    J=(1-c)**1.5*A/2*(a1-(n+1)*T(3,1)+(n+1)**2*T(3,3)/3)
    return G,J


def score37(t,m,r,c):
    if not (math.isfinite(t) and math.isfinite(c)):
        raise ValueError('nonfinite')
    if not 0<=c<1: return t,t
    G,J=coefficients(m,r,c)
    if not math.isfinite(G+J) or G<=0: raise ArithmeticError('gain')
    clip=lambda x:max(-1.,min(1.,x))
    u=t/G
    return clip(u),clip(u-(J/G)*u**3)
