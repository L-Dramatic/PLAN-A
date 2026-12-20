"""025 合成抽样和真值评测。只保留块汇总。"""
import numpy as np

from score025 import score

TAUS = (.45,.25)
LAM = (0.,.18777943860856183,3.4301459729446515)
SIZES = (100,200,400)
R = (5,20)
BLOCKS,N = 64,64000
METHODS = ("T","T_beta","T_F","T_J","T_L")
PAIRS = (("T_J","T"),("T_J","T_beta"),("T_J","T_F"),("T_J","T_L"),("T_beta","T"))
QS = (1,2000)


def require(ok,label):
    if not ok:
        raise ValueError(label)


def theory(m,r,tau,lam):
    t = lam/r
    a = -tau*(1-tau*tau)/(2*(m-1))
    d = tau*((.5*t+.75*t*t)/(m-1)+.75*t*t/(m*(r-1)))
    return a,d,a+d


def predictions():
    out = []
    for i,tau in enumerate(TAUS):
        for j,lam in enumerate(LAM):
            for m in SIZES:
                for r in R:
                    a,d,p = theory(m,r,tau,lam)
                    main = int(i==0 and j>0 and m in (100,400) and r==5)
                    out.append(dict(i=i,j=j,m=m,r=r,tau=tau,lam=lam,main=main,a=a,d=d,p=p,
                                    d_diff=theory(m,5,tau,lam)[1]-theory(m,20,tau,lam)[1]))
    return out


def common(prefix,m,size):
    rng = np.random.default_rng([*prefix,0])
    return rng.chisquare(m-1,size),rng.standard_normal(size),rng.chisquare(m-2,size)


def project(m,tau,lam,r,L,G,U,K):
    s = np.sqrt(1-tau*tau+lam/r)
    w = tau*np.sqrt(L)+s*G
    n = m-1
    return L/n,np.sqrt(L)*w/n,(w*w+s*s*U)/n,lam*K/(m*(r-1))


def draw(prefix,m,tau,lam,r,shared):
    df = m*(r-1)
    K = np.random.default_rng([*prefix,r]).chisquare(df,len(shared[0]))
    return project(m,tau,lam,r,*shared,K)


def losses(values,tau,q):
    return {k:(x.reshape(-1,q).mean(1)-tau)**2 for k,x in values.items()}


def evaluate(m,r,tau,stats):
    A,B,V,H = stats
    values,clips,floor,nonpos = score(*stats,m,r)
    if (H==0).all():
        require(np.max(abs(values["T"]-B/np.sqrt(A*V)))<=1e-11,"zero Pearson")
        if r==5:
            require(np.array_equal(values["T_beta"],values["T"]) and
                    np.array_equal(values["T_J"],values["T_F"]),"zero candidates")
    raw = values["T"]-tau
    cv = (B-tau)-tau*((A-1)+(V-H/r-1))/2
    e = raw-cv
    row = dict(n=len(A),floor=floor,nonpositive=nonpos,naive=float(raw.mean()),
               lcv=float(cv.mean()),e=float(e.mean()))
    require(abs(row["naive"]-row["lcv"]-row["e"])<=1e-12,"identity")
    for k,x in values.items():
        row[k+"_bias"] = float((x-tau).mean())
        row[k+"_clip"] = clips[k]
    for q in QS:
        err = losses(values,tau,q)
        for k,x in err.items():
            row[k+"_mse"+str(q)] = float(x.mean())
        if r==5:
            for a,b in PAIRS:
                u = err[a]-err[b]
                label = a+"_vs_"+b+"_"+str(q)
                row[label+"_better"] = int((u<0).sum())
                row[label+"_worse"] = int((u>0).sum())
    require(all(np.isfinite(x) for x in row.values()),"nonfinite")
    return row


def block(i,j,m,b):
    require(i in range(2) and j in range(3) and m in SIZES and b in range(BLOCKS),"grid")
    prefix = [25,i,j,m,b]
    shared = common(prefix,m,N)
    out = []
    for r in R:
        stats = draw(prefix,m,TAUS[i],LAM[j],r,shared)
        out.append(dict(i=i,j=j,m=m,r=r,b=b,**evaluate(m,r,TAUS[i],stats)))
    return out
