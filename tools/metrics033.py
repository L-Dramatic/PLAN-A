"""配对差只按 b 推断，错配只作点估计。"""
import numpy as np
from freeze033 import B,Q,CHUNK,UNITS,check

PATH = ("UH","UG","Ut","Ft")
CONDITIONS = [("UH",100),("UH",500),("UH",2000),("UG",500),("Ut",500),("Ft",500)]


def inner(x,y,k):
    q = x.shape[-1]
    a = (q-k)/(k*(q-1))
    return (1-a)*x.mean(-1)*y.mean(-1)+a*(x*y).mean(-1)


def risk(z,s,k,q=Q):
    a = (q-k)/(k*(q-1))
    return (1-a)*z**2+a*s


def loss_pair(t,h,k):
    return inner(t[0]-h,t[0]-h,k)-inner(t[1]-h,t[1]-h,k)


def off_terms(t,h,mean_k,mean_h,n,k):
    other = mean_h+(mean_h-h)/(n-1)
    return loss_pair(t,other,k),inner(t[0]-t[1]-mean_k,h-mean_h,k)


def direction(x):
    return "A" if x<0 else "B" if x>0 else "tie"


def decide(lower,upper,complete=True):
    if not complete:
        return "incomplete"
    return "A" if upper<0 else "B" if lower>0 else "insufficient"


def stats(d):
    n = len(d)
    check(d.shape==(n,) and n>1 and np.isfinite(d).all(),"invalid denominator")
    mu,se = float(d.mean()),float(d.std(ddof=1)/np.sqrt(n))
    lo,hi = mu-3*se,mu+3*se
    return dict(n=n,delta=mu,mcse=se,lower=lo,upper=hi,direction=direction(mu),verdict=decide(lo,hi),
                negative=int((d<0).sum()),positive=int((d>0).sum()),ties=int((d==0).sum()),
                minimum=float(d.min()),min_b=int(d.argmin()),maximum=float(d.max()),max_b=int(d.argmax()))


def summary(x,y):
    a,b = float(x.mean()),float(y.mean())
    return dict(mse_A=a,mse_B=b,rmse_A=a**.5,rmse_B=b**.5,
                reduction=100*(1-(a/b)**.5) if b else "NA",**stats(x-y))


def analyze(bank,rows):
    check(len(rows)==B*4 and [(r["b"],r["unit"]) for r in rows]==
          [(i,u) for i in range(B) for u in UNITS],"missing b or unit")
    def arr(k):
        return np.array([r[k] for r in rows]).reshape(B,4)
    table,comp,leave = [],[],[]
    risks = {(key,k,c):risk(arr(key+"_"+c+"_z"),arr(key+"_"+c+"_s"),k)
             for key,k in CONDITIONS for c in "AB"}
    off,ip = arr("d_off"),arr("center_ip")
    for key,prev,field in [("UG","UH","HG_ip"),("Ut","UG","Gt_ip")]:
        change = risks[key,500,"A"]-risks[key,500,"B"]-risks[prev,500,"A"]+risks[prev,500,"B"]
        check(np.max(abs(change+2*arr(field)))<1e-13,"switch")
    for name,idx in [(str(u),[j]) for j,u in enumerate(UNITS)]+[("all",list(range(4)))]:
        def mean(x):
            return x[:,idx].mean(1)
        series = {}
        for key,k in CONDITIONS:
            x,y = [mean(risks[key,k,c]) for c in "AB"]
            stat = summary(x,y)
            table.append(dict(bank=bank,unit=name,protocol=key,k=k,**stat))
            if k==500:
                series[key] = x-y
        for left,right in zip(PATH,PATH[1:]):
            comp.append(dict(bank=bank,unit=name,contrast=right+"-"+left,**stats(series[right]-series[left])))
        d = float(mean(off).mean())
        gap = float(series["UH"].mean()-d)
        cross = float(-2*mean(ip).sum()/(B-1))
        check(abs(gap-cross)<1e-13,"off identity")
        for kind,value in (("off",d),("UH-off",gap),("center_check",cross)):
            fields = {k:"NA" for k in stats(series["UH"])}
            fields.update(delta=value,direction=direction(value))
            comp.append(dict(bank=bank,unit=name,contrast=kind,**fields))
    base = stats(series["UH"])
    def record(axis,j,d):
        stat = stats(d)
        leave.append(dict(bank=bank,axis=axis,omit=j,**{k:stat[k] for k in
            ("n","delta","mcse","lower","upper","direction","verdict")}))
    for j in range(B//CHUNK):
        record("block",j,series["UH"][np.arange(B)//CHUNK!=j])
    for j,u in enumerate(UNITS):
        record("unit",u,np.delete(risks["UH",500,"A"]-risks["UH",500,"B"],j,axis=1).mean(1))
    sensitivity = {}
    for axis in ("block","unit"):
        v = [x for x in leave if x["axis"]==axis]
        sensitivity[axis] = dict(sign_changes=sum(x["direction"]!=base["direction"] for x in v),
              decision_changes=sum(x["verdict"]!=base["verdict"] for x in v),
              ranges={k:[min(x[k] for x in v),max(x[k] for x in v)] for k in ("delta","lower","upper")})
    pause = (any(x["verdict"]!=base["verdict"] for x in leave) or
             any(x*base["delta"]<=0 for x in (float(series["UG"].mean()),d)))
    return (table,comp,leave),dict(primary=bank=="cifar10",gate=base,sensitivity=sensitivity,
                                   off=d,gap=gap,center_check=cross,pause=bool(pause))
