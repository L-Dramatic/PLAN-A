"""正式端点调用作者路径。另从公开系数表独立积分核验。"""
import csv
import math
from pathlib import Path
import sys
import numpy as np
from scipy.stats import rankdata
from recompute038 import replay
from audit037 import direct as integrate_f,batch,angle


def direct(m,r,c):
    if c==0 or c>=1e-6:
        return integrate_f(m,r,c)
    # Nearly identical replicas can leave roundoff in the sample variance.
    # Compactify F before quadrature so its upper limit stays finite.
    from scipy.special import beta,betaln,betaincc
    from scipy.integrate import quad
    n,d=m-1,m*(r-1)
    cut=.75*d/(.75*d+c*n)
    def moment(j,k):
        a,b=d/2,(n+j)/2
        def kernel(x):
            v=max(.25,1-c*n*x/(d*(1-x)))**(-.5)
            return math.exp((a-1)*math.log(x)+(b-1)*math.log1p(-x)-betaln(a,b))*angle(v,n,k)
        value,err=quad(kernel,0,cut,epsabs=1e-13,epsrel=1e-13)
        assert err<1e-9
        return value+betaincc(a,b,cut)*angle(2.,n,k)
    g=moment(1,1)
    h=g-(n+1)*moment(3,1)+(n+1)**2/3*moment(3,3)
    a=2*math.pi/beta(n/2,.5)**2/n
    return a*math.sqrt(1-c)*g,.5*a*(1-c)**1.5*h


def audit(x,ma,z,moments,xr,yr,sp,tau,pq,tq,row,reference):
    from _rmse_corrected import _estimate,_spearman_kendall
    from corrected_lds import corrected_pearson
    r,m,q=ma.shape
    auth=_estimate("corrected",x,ma)
    errors={"author":abs(auth-row["Orig"]),"ordinary":0.,"integral":0.}
    def near(a,b,kind="ordinary"):
        if isinstance(a,str) or isinstance(b,str):
            assert a==b
            return
        err=float(np.max(np.abs(np.subtract(a,b))))
        assert err<=(1e-9 if kind=="integral" else 1e-11),(kind,err)
        errors[kind]=max(errors[kind],err)
    assert errors["author"]<=1e-11
    y=sum(ma[i] for i in range(r))/r
    assert np.array_equal(z,y)
    for arr,fast in ((x,xr),(y,yr)):
        ranks=rankdata(arr,axis=0,method="average")
        assert np.array_equal(fast[1].T,2*ranks)
        pairs=np.array([np.sum(v*(v-1)//2) for v in
                        (np.unique(col,return_counts=True)[1] for col in arr.T)])
        assert np.array_equal(pairs,fast[2])
    direct_sp,direct_k=_spearman_kendall(x,y)
    near(sp,direct_sp)
    assert np.array_equal(tau,direct_k)
    a=x.T.copy()
    b=y.T.copy()
    a-=a.mean(1,keepdims=True)
    b-=b.mean(1,keepdims=True)
    A=(a*a).sum(1)/(m-1)
    V=(b*b).sum(1)/(m-1)
    # Independent explicit row loop, preserving the physical order under cancellation.
    mx,my=sum(x)/m,sum(y)/m
    C=sum((i-mx)*(j-my) for i,j in zip(x,y))/(m-1)
    S=sum(((ma[j]-y)**2).sum(0) for j in range(r))/(m*(r-1))
    for name,l,u in zip(("A","V","S","cov"),moments,(A,V,S,C)):
        delta=abs(l-u)
        scale=np.maximum(abs(l),abs(u))
        assert (delta<=1e-11+1e-12*scale).all(),name
        errors[name+"_abs"]=float(delta.max())
        errors[name+"_rel"]=float(np.divide(delta,scale,out=np.zeros_like(delta),where=scale>0).max())
    raw=V-S/r
    p=C/np.sqrt(A*V)
    theta=C/np.sqrt(A*np.maximum(raw,V/4))
    near(pq,p)
    near(tq,theta.clip(-1,1))
    author_q,diag=corrected_pearson(x,y,ma.var(0,ddof=1).mean(0)/r,clip=2.)
    near(tq,author_q)
    v0,s0=moments[1:3]
    assert np.array_equal(diag["floored"],raw<V/4)
    for test in (lambda v,s:v-s/r==v/4,lambda v,s:v-s/r<=0,lambda v,s:abs(v-s/r)<1e-12):
        assert np.array_equal(test(V,S),test(v0,s0))
    assert np.array_equal(abs(theta)>1,abs(pq*np.sqrt(v0/np.maximum(v0-s0/r,v0/4)))>1)
    lams=[s/w for s,w in zip(S,raw) if abs(w)>=1e-12]
    from statistics import median
    lam=median(lams) if lams else "NA"
    assert row["negative"]==sum(v<0 for v in lams)
    c=math.fsum(S/(r*V))/q*((m-3)/(m-1))
    alt=dict(row,N=math.fsum(direct_sp)/q,K=math.fsum(direct_k)/q,
             p=math.fsum(p)/q,theta=math.fsum(theta.clip(-1,1))/q,chat=c,lam=lam)
    for k in ("N","K","p","theta","chat","lam"):
        near(row[k],alt[k])
    if not reference:
        for u,suffix in [(0.,"0"),(c,"")]:
            if 0<=u<1:
                for key,t in zip(("G","J"),direct(m,r,u)):
                    near(row[key+suffix],t,"integral")
                    alt[key+suffix]=t
    for k,z0 in replay(alt,reference).items():
        if isinstance(z0,int):
            assert row[k]==z0
        else:
            near(row[k],z0,"integral" if k.removeprefix("mult_") in ("Ratio","Num","Ratio3") else "ordinary")
    return errors


def main(folder):
    shared={}
    with (folder/"repeat.csv").open() as f:
        for t in csv.DictReader(f):
            k=t["bank"],int(t["m"]),int(t["r"]),int(t["b"])
            v=tuple(t[i] for i in ("chat","G","J","G0","J0"))
            assert shared.setdefault(k,v)==v
    assert len(shared)==4096
    worst=0.
    for m in (32,64):
        for r in (2,3):
            g0,j0=direct(m,r,0.)
            cells=[]
            for (_,a,b,_),v in shared.items():
                if (m,r)!=(a,b):
                    continue
                c,g,j,h,u=v
                worst=max(worst,abs(float(h)-g0),abs(float(u)-j0))
                if not 0<=float(c)<1:
                    assert g==j=="NA"
                elif float(c)<1e-6:
                    x,y=direct(m,r,float(c))
                    worst=max(worst,abs(float(g)-x),abs(float(j)-y))
                else:
                    cells.append(list(map(float,(c,g,j))))
            if cells:
                c,g,j=np.array(cells).T
                x,y=batch(m,r,c)
                worst=max(worst,float(abs(x-g).max()),float(abs(y-j).max()))
    assert worst<=1e-9
    print(dict(keys=len(shared),max_abs=worst))


if __name__=="__main__":
    main(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/"reports/038")
