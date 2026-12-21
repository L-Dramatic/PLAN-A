"""预报与人工高斯模型验证。候选不导入本模块。"""
from model037 import coefficients,kernel37
from model036 import gain
from audit037 import direct,angle,predictions
from freeze030 import ROOT,confirm,check,seal
import numpy as np

anchors={'cifar10':(3.4301459729446515,.25,300,35),
         'qnli':(.18777943860856183,.45,400,15)}

def models(m,r,lam,rho):
    n=m-1
    z=lam/r
    beta=(.5*z+.75*z*z)/n+.75*z*z/(m*(r-1))
    G,J=coefficients(m,r,lam/(lam+r))
    return dict(L=G,N=G+J*rho**2,D=1+beta-(1-rho**2)/(2*n),
                S=G+rho**2/(2*n))

def forecast(bank,m,r):
    lam,rho,M,Rh=anchors[bank]
    model=models(m,r,lam,rho)
    ref=models(M,Rh,lam,rho)
    return {k:100*(1-ref[k]/g) for k,g in model.items()}


EXPECTED="""cifar10 32 2 -1.776725 -1.807789 +13.362815 -1.682899
cifar10 32 3 +2.223658 +2.249328 +4.917658 +2.309855
cifar10 64 2 +0.288874 +0.314071 +7.161956 +0.327809
cifar10 64 3 +2.168442 +2.205221 +2.560012 +2.205730
cifar10 128 2 +1.157098 +1.167706 +3.762908 +1.170824
cifar10 128 3 +1.447643 +1.462252 +1.357229 +1.461259
qnli 32 2 -1.289159 -1.003213 -1.005519 -0.980414
qnli 32 3 -1.376981 -1.091551 -1.085642 -1.067678
qnli 64 2 -0.572894 -0.441450 -0.441633 -0.435906
qnli 64 3 -0.613687 -0.482365 -0.480733 -0.476578
qnli 128 2 -0.222107 -0.168700 -0.168754 -0.167436
qnli 128 3 -0.241823 -0.188448 -0.188072 -0.187126"""


def simulate(m,r,c,rho):
    # 正交去均值后的 n 个标准坐标。条件生成相关向量的平行与垂直分量。
    rng=np.random.default_rng([37,m,r])
    n=m-1
    d=m*(r-1)
    count=1000000
    l2=np.sqrt(rng.chisquare(n,count))
    w=c*n*rng.chisquare(d,count)/(d*l2**2)
    v=np.maximum(1-w,.25)**(-.5)
    noise=rng.standard_normal(count)
    perp=rng.chisquare(n-1,count)
    shift=rho*np.sqrt(1-c)*l2/np.sqrt(1-rho**2*(1-c))
    def score(a):
        return np.clip(v*a/np.sqrt(a*a+perp),-1,1)
    y=(score(shift+noise)+score(shift-noise))/2
    g,j=coefficients(m,r,c)
    return dict(count=count,mean=y.mean(),mcse=y.std(ddof=1)/np.sqrt(count),
                L=g*rho,N=g*rho+j*rho**3,dist_L=abs(y.mean()-g*rho),dist_N=abs(y.mean()-g*rho-j*rho**3))


def main():
    out=ROOT/"runs/report037"
    out.mkdir(exist_ok=True)
    doc=dict(anchors=anchors,points={})
    theory=dict(points={},simulation={})
    angular=[]
    integral=[]
    lines=[]
    for bank,(lam,rho,M,R) in anchors.items():
        pts=doc["points"][bank]={}
        for m,r in [(a,b) for a in (32,64,128) for b in (2,3)]+[(M,R)]:
            c=lam/(lam+r)
            for v in (1.,1.1,1.5,1.99,2.):
                for k in (1,3):
                    angular.append(abs(kernel37(v,m-1,k)-angle(v,m-1,k)))
            for w in (0.,c):
                g,j=coefficients(m,r,w)
                a,b=direct(m,r,w)
                integral.extend([abs(g-a),abs(j-b),abs(g-gain(m,r,w))])
                theory["points"][f"{bank}_{m}x{r}_{int(w>0)}"]=dict(c=w,G=g,J=j,direct_G=a,direct_J=b)
            if m!=M:
                pts[f"{m}x{r}"]=forecast(bank,m,r)
                lines.append(" ".join([bank,str(m),str(r)]+[f"{x:+.6f}" for x in pts[f"{m}x{r}"].values()]))
            if (m,r)==(32,2):
                theory["simulation"][bank]=simulate(m,r,c,rho)
    print(*lines,sep="\n")
    check(lines==EXPECTED.splitlines(),"appendix A")
    theory.update(angular=max(angular),integral=max(integral),forecast=predictions(doc))
    check(max(angular+integral)<1e-9,"integration")
    confirm(out/"forecast.json",doc)
    confirm(out/"forecast.sha256.json",dict(sha256=seal(doc)))
    confirm(out/"theory.json",theory)
    print(seal(doc),max(angular),max(integral),theory["simulation"])


if __name__=="__main__":
    main()
