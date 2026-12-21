"""独立积分检查及交付后增益表复核。不导入生产模型。"""
import csv
import json
import math
from pathlib import Path
import sys
from scipy.integrate import quad
from scipy.special import beta,betainc,betaincc,betaincinv,betaln


def angle(v,n):
    b = (n-1)/2
    # 直接在 z 轴积分，含饱和区
    def density(z):
        return z*min(1.,v*z)*(1-z*z)**(b-1)
    return 2*n*quad(density,0,1,points=[1/v],epsabs=1e-14,epsrel=1e-13)[0]/beta(.5,b)


def angular(v,n):
    b = (n-1)/2
    z = 1/v**2
    return v*betainc(1.5,b,z)+n*(1-z)**b/(b*beta(.5,b))


def invert(m,r,p):
    d,n = m*(r-1),m-1
    t = betaincinv(n/2,d/2,p)
    return .75*(d/n)*t/(1-t)


def independent(m,r,c,a,slow=False):
    # 以 F(d,n+1) 为变量，独立计算密度、尾概率和卡方长度因子
    n,d = m-1,m*(r-1)
    k = 1-a**(-2)
    p = betainc(n/2,d/2,n*c/(n*c+d*k))
    cut = k*(n+1)/(c*n)
    q = d/(n+1)
    const = d/2*math.log(q)-betaln(d/2,(n+1)/2)
    func = angle if slow else angular
    def integrand(t):
        density = math.exp(const+(d/2-1)*math.log(t)-(d+n+1)/2*math.log1p(q*t))
        return density*func(1/math.sqrt(max(a**-2,1-c*n*t/(n+1))),n)
    low,err = quad(integrand,0,cut,points=[min(1.,cut)],epsabs=2e-11,epsrel=2e-11,limit=200)
    assert err<1e-9
    tail = betainc((n+1)/2,d/2,1/(1+q*cut))
    length2 = 2*math.pi/beta(n/2,.5)**2
    return p,math.sqrt(1-c)*length2/n*(low+tail*func(a,n))


def forecast_check(doc):
    c0 = invert(250,2,doc["p0"])
    lam = 2*c0/(1-c0)
    gh = independent(300,35,lam/(lam+35),2,True)[1]
    errors = [abs(gh-doc["G_H"]),abs(lam-doc["lambda0"])]
    for point in doc["points"].values():
        m,r,a = (point[k] for k in ("m","r","cap"))
        p,g = independent(m,r,lam/(lam+r),a,True)
        errors.extend(abs(point[k]-x) for k,x in dict(floor=p,G=g,latent=1-1/g,relative=1-gh/g).items())
    assert max(errors)<1e-9
    return max(errors)


def main(folder):
    err = forecast_check(json.loads((folder/"forecast.json").read_bytes()))
    worst = count = 0
    with (folder/"gains.csv").open(encoding="utf8",newline="") as fp:
        for row in csv.DictReader(fp):
            m,r,j = map(int,(row["m"],row["r"],row["floor_count"]))
            c = invert(m,r,j/2000) if 0<j<2000 else None
            if c is not None and 0<c<1:
                p,g = independent(m,r,c,2)
                diff = max(abs(p-j/2000),abs(c-float(row["c"])),abs(g-float(row["G"])))
                assert diff<1e-9 and row["fallback"]=="none"
                worst = max(worst,diff)
            else:
                assert row["fallback"]==("zero" if j==0 else "one" if j==2000 else "invalid_c")
                assert row["G"]=="NA"
            count += 1
    print(dict(forecast_error=err,keys=count,gain_error=worst))


if __name__=="__main__":
    main(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/"reports/036")
