"""026 枚举经验目标和评测。预测必须已落盘并通过回读。"""
import math

import numpy as np

from freeze026 import CHUNK, METHODS, check

FIELDS = ("U","V_ind","V_cross","R_shared","R_ind","K","U_lo","U_hi","bias","bias_lo",
          "bias_hi","rmse_lo","rmse_hi","single_mse","rmse")


def truth(x,y):
    mu = y.mean(0)
    xc,yc = x-x.mean(0),mu-mu.mean(0)
    den = np.sqrt(np.sum(xc**2,axis=0)*np.sum(yc**2,axis=0))
    check(np.isfinite(den).all() and (den>0).all(),"undefined target")
    tau = (xc*yc).sum(0)/den
    other = np.array([np.corrcoef(a,b)[0,1] for a,b in zip(x.T,mu.T,strict=True)])
    err = float(np.max(abs(tau-other)))
    check(err<=1e-11,"target audit")
    lam = y.var(0,ddof=0).mean(0)/mu.var(0,ddof=0)
    check(np.isfinite(lam).all() and len(lam)%2==0,"lambda")
    lo,hi = np.argsort(lam,kind="stable").reshape(2,-1)
    info = dict(target=float(tau.mean()),target_lo=float(tau[lo].mean()),target_hi=float(tau[hi].mean()),
                lambda_quartiles=np.quantile(lam,[.25,.50,.75]).tolist(),truth_max_abs=err,
                ties=int(len(lam)-len(np.unique(lam))),Q=len(tau))
    return tau,lo,hi,info


def classify(rows):
    if len(rows)!=4 or not all(math.isfinite(r[k]) for r in rows for k in ("upper","lower")):
        return "incomplete"
    if all(v["upper"]<0 for v in rows):
        return "retain"
    if any(v["lower"]>0 for v in rows):
        return "stop"
    return "insufficient"


def contrast(j,h,zj,zh,idx):
    d = zj[idx]**2-zh[idx]**2
    delta,se = float(d.mean()),float(d.std(ddof=1)/np.sqrt(len(d)))
    low,high = delta-3*se,delta+3*se
    row = dict(delta=delta,se=se,lower=low,upper=high,
        rmse_pct=100*(j["rmse"]/h["rmse"]-1) if h["rmse"]>0 else None,
        independent_pct=100*(math.sqrt(j["R_ind"]/h["R_ind"])-1) if min(j["R_ind"],h["R_ind"])>0 else None,
        win=int((d<0).sum()),loss=int((d>0).sum()),tie=int((d==0).sum()),
        best_b=int(idx[d.argmin()]),worst_b=int(idx[d.argmax()]),
        best=float(d.min()),worst=float(d.max()))
    row.update({"diff_"+k:j[k]-h[k] for k in FIELDS})
    check(abs(row["diff_R_shared"]-delta)<1e-13,"contrast")
    return row


def decomposition(z,lo,hi,single,ind,squared_mean):
    n = len(z)
    def part(v):
        return float(v.mean()**2-v.var(ddof=1)/n)
    u,ul,uh = map(part,(z,lo,hi))
    K = float(lo.mean()*hi.mean()-np.cov(lo,hi,ddof=1)[0,1]/n)
    shared = float((z**2).mean())
    cross = float(z.var(ddof=1)-ind)
    check(abs(u-(ul+uh+2*K)/4)<=1e-12 and abs(shared-u-ind-cross)<=1e-12,"identity")
    return dict(U=u,U_lo=ul,U_hi=uh,K=K,V_ind=ind,V_cross=cross,R_ind=u+ind,R_shared=shared,
        rmse=math.sqrt(shared),ind_rmse=math.sqrt(u+ind) if u+ind>0 else None,
        bias=float(z.mean()),bias_lo=float(lo.mean()),bias_hi=float(hi.mean()),
        opposite=int(lo.mean()*hi.mean()<0),rmse_lo=float(np.sqrt((lo**2).mean())),
        rmse_hi=float(np.sqrt((hi**2).mean())),single_mse=float(single.mean()),
        mean_query_bias_sq=squared_mean)


def metrics(errors,lo,hi,chunk):
    n,q = errors.shape
    check(n%chunk==0 and n>chunk+1 and np.isfinite(errors).all(),"errors")
    z = errors.mean(1)
    a,b = errors[:,lo].mean(1),errors[:,hi].mean(1)
    check(np.max(abs(z-(a+b)/2))<=1e-12,"halves")
    single = np.mean(errors**2,axis=1)
    center = errors.mean(0)
    # 各块对同一中心的和与平方和，去块后重新中心化。
    d = (errors-center).reshape(-1,chunk,q)
    sums = d.sum(1)
    ss = (d*d).sum(1)
    total,square = sums.sum(0),ss.sum(0)
    results = []
    for omit in range(-1,n//chunk):
        idx = np.flatnonzero(np.arange(n)//chunk!=omit)
        size = len(idx)
        s,t = (total,square) if omit<0 else (total-sums[omit],square-ss[omit])
        ind = float(np.mean((t-s*s/size)/(size-1))/q)
        moment = float(np.mean((center+s/size)**2))
        if omit==-1:
            check(abs(ind-errors.var(0,ddof=1).mean()/q)<1e-13,"independent")
        check(abs(ind-(single[idx].mean()-moment)*size/(size-1)/q)<1e-12,"moment")
        results.append(decomposition(z[idx],a[idx],b[idx],single[idx],ind,moment))
    return (z,a,b,single),results


def assess(bank,v,items,target,chunk=CHUNK):
    tau,lo,hi,info = target
    n,methods,q = v.shape
    check(len(tau)==q and methods==5 and [i["b"] for i in items]==list(range(n)),"complete")
    rows,summary,decomp,leave,comparisons = [],[],[],[],[]
    results,means = {},{}
    for j,name in enumerate(METHODS):
        (z,a,b,single),results[name] = metrics(v[:,j,:]-tau,lo,hi,chunk)
        means[name] = z
        for t,rec in enumerate(items):
            row = dict(bank=bank,b=t,method=name,q=q,n_lo=len(lo),n_hi=len(hi),score=rec["means"][j],
                target=info["target"],target_lo=info["target_lo"],target_hi=info["target_hi"],
                z=float(z[t]),z_lo=float(a[t]),z_hi=float(b[t]),single_mse=float(single[t]),
                distinct=rec["distinct"],repeated=rec["repeated"],floor=rec["floor"],
                nonpositive=rec["nonpositive"],clip=rec["clip"][name])
            check(abs(row["score"]-row["target"]-row["z"])<=1e-12,"target")
            rows.append(row)
    calls = []
    for omit in range(-1,n//chunk):
        idx = np.flatnonzero(np.arange(n)//chunk!=omit)
        contrasts = {k:contrast(results["T_J"][omit+1],results[k][omit+1],means["T_J"],means[k],idx)
                     for k in METHODS[:-1]}
        verdict = classify(list(contrasts.values()))
        calls.append(verdict)
        for name in METHODS:
            data = results[name][omit+1]
            key = dict(bank=bank,method=name,n=len(idx))
            if omit>=0:
                leave.append(dict(**key,omit=omit,verdict=verdict,**data,**contrasts.get(name,{})))
            else:
                decomp.append(dict(**key,**data))
                summary.append(dict(**key,verdict=verdict,target=info["target"],
                    score=float(v[:,METHODS.index(name),:].mean()),bias=data["bias"],mse=data["R_shared"],
                    rmse=data["rmse"],single_mse=data["single_mse"],single_rmse=math.sqrt(data["single_mse"]),
                    clip=sum(x["clip"][name] for x in items),floor=sum(x["floor"] for x in items),
                    nonpositive=sum(x["nonpositive"] for x in items)))
                if name in contrasts:
                    comparisons.append(dict(**key,verdict=verdict,**contrasts[name]))
    result = dict(verdict=calls[0],leave=calls[1:],target=info,
        distinct_mean=sum(x["distinct"] for x in items)/n,repeat_count=sum(x["repeated"] for x in items),
        first_last=[items[0]["audit"],items[-1]["audit"]])
    return result,dict(summary=summary,repeat=rows,comparison=comparisons,decomposition=decomp,leave_one=leave)
