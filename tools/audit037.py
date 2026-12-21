"""以余弦密度及 F 密度复算。公开复核无需生产评分器或实验缓存。"""
import csv
import json
import math
import sys
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from scipy.special import beta,betainc,betaln,roots_legendre
from audit036 import invert,independent


def angle(v,n,k):
    b=(n-1)/2
    def f(z):
        return z**k*min(v*z,1.)*(1-z*z)**(b-1)
    return 2*n*quad(f,0,1,points=[1/v],epsabs=1e-15,epsrel=2e-13)[0]/beta(.5,b)


def direct(m,r,c):
    n,d=m-1,m*(r-1)
    A=2*math.pi/beta(n/2,.5)**2/n
    def moment(j,k):
        if c==0:
            return angle(1,n,k)
        q=d/(n+j)
        cut=.75*(n+j)/(c*n)
        def f(x):
            z=q*x/(1+q*x)
            pdf=math.exp(d/2*math.log(z)+(n+j)/2*math.log1p(-z)-betaln(d/2,(n+j)/2))/x
            return pdf*angle(1/math.sqrt(max(1-c*n*x/(n+j),.25)),n,k)
        val,e=quad(f,0,cut,points=[min(1.,cut),min(2.,cut)],epsabs=1e-13,epsrel=1e-13,limit=250)
        assert e<1e-9
        return val+betainc((n+j)/2,d/2,1/(1+q*cut))*angle(2,n,k)
    g=moment(1,1)
    h=g-(n+1)*moment(3,1)+(n+1)**2/3*moment(3,3)
    return A*math.sqrt(1-c)*g,.5*A*(1-c)**1.5*h


def predictions(doc):
    errors=[]
    for bank,(lam,rho,M,R) in dict(cifar10=(3.4301459729446515,.25,300,35),
                                   qnli=(.18777943860856183,.45,400,15)).items():
        def calc(m,r):
            g,j=direct(m,r,lam/(lam+r))
            z,n=lam/r,m-1
            return dict(L=g,N=g+j*rho*rho,D=1+(.5*z+.75*z*z-.5+.5*rho*rho)/n+
                        .75*z*z/(m*r-m),S=g+rho*rho/(2*n))
        h=calc(M,R)
        for m in (32,64,128):
            for r in (2,3):
                for k,g in calc(m,r).items():
                    y=doc["points"][bank][f"{m}x{r}"][k]
                    errors.append(abs(100*(g-h[k])/g-y))
    assert max(errors)<1e-9
    return float(max(errors))


def batch(m,r,c):
    # 对每个 c 在保护点拆分，F 密度直接作固定阶 Gauss-Legendre 积分。
    n,d=m-1,m*(r-1)
    A=2*math.pi/beta(n/2,.5)**2/n
    nodes,weights=roots_legendre(160)
    b=(n-1)/2
    def K(v,k):
        z=v**-2
        tail=n*(1-z)**b/(b*beta(.5,b))
        if k==1:
            return v*betainc(1.5,b,z)+tail
        return 3*v/(n+2)*betainc(2.5,b,z)+tail*(1+b*z)/(1+b)
    def T(j,k):
        cut=.75*(n+j)/(c*n)
        x=cut[:,None]*((nodes+1)/2)
        u=d*x/(n+j)
        dens=np.exp(.5*d*np.log(u)-.5*(d+n+j)*np.log1p(u)-betaln(d/2,(n+j)/2))/x
        value=(dens*K((1-.75*(nodes+1)/2)**(-.5),k))@weights*cut/2
        return value+betainc((n+j)/2,d/2,1/(1+cut*d/(n+j)))*K(2.,k)
    a=T(1,1)
    return A*np.sqrt(1-c)*a,A*.5*(1-c)**1.5*(a-(n+1)*T(3,1)+(n+1)**2/3*T(3,3))


def main(folder):
    err=predictions(json.loads((folder/"forecast.json").read_bytes()))
    worst=0.
    groups={}
    hits=set()
    with (folder/"gains.csv").open() as fp:
        rows=list(csv.DictReader(fp))
    for t in rows:
        m,r,j=int(t["m"]),int(t["r"]),int(t["floor_count"])
        key=m,r,j
        if key not in hits:
            hits.add(key)
            c=invert(m,r,j/2000) if 0<j<2000 else None
            if c is not None and 0<c<1:
                _,g=independent(m,r,c,2)
                worst=max(worst,abs(g-float(t["floor_G"])),abs(c-float(t["floor_c"])))
                assert t["fallback"]=="none"
            else:
                assert t["fallback"]==("zero" if j==0 else "one" if j==2000 else "invalid_c")
        c=float(t["chat"])
        if 0<c<1:
            groups.setdefault((m,r),[]).append([c,float(t["G"]),float(t["J"])])
        elif c==0:
            g,j=direct(m,r,0)
            worst=max(worst,abs(g-float(t["G"])),abs(j-float(t["J"])))
        else:
            assert t["cal_fallback"]=="invalid_c"
    for (m,r),v in groups.items():
        c,g,j=np.array(v).T
        x,y=batch(m,r,c)
        worst=max(worst,float(abs(x-g).max()),float(abs(y-j).max()))
    assert worst<1e-9 and len(rows)==24576
    print(dict(forecast_error=err,keys=len(hits),rows=len(rows),gain_error=worst))


if __name__=="__main__":
    main(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/"reports/037")
