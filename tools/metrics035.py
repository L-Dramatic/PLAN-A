"""按查询组精确积分，按重复配对。moment 和 partitions 来自 034 任务书。"""
from freeze035 import CONFIG, Q,B,UNITS,KS,CHUNK,check
import math
import numpy as np

def partitions(ids):
    if not ids:
        yield ()
        return
    i = ids[0]
    for p in partitions(ids[1:]):
        yield ((i,),) + p
        for j in range(len(p)):
            yield p[:j] + ((i,) + p[j],) + p[j+1:]

def moment(k, *cols):
    # 向量最后一维为查询，允许前面有相同的批维
    Q, r = cols[0].shape[-1], len(cols)
    assert 1 <= k <= Q and 1 <= r <= 4
    sums = {}
    def joint(block):
        if block not in sums:
            v = cols[block[0]]
            for j in block[1:]:
                v = v * cols[j]
            sums[block] = v.sum(axis=-1, dtype=np.float64)
        return sums[block]
    def distinct(blocks):
        if len(blocks) == 1:
            return joint(blocks[0])
        first, rest = blocks[0], blocks[1:]
        ans = joint(first) * distinct(rest)
        for j, other in enumerate(rest):
            merged = tuple(sorted(first+other))
            ans = ans - distinct(rest[:j] + (merged,) + rest[j+1:])
        return ans
    result = 0.
    for blocks in partitions(tuple(range(r))):
        m = len(blocks)
        if m <= k:
            result = result + (math.perm(k,m)/math.perm(Q,m)) * distinct(blocks)
    return result / (k**r)


def full(t,f,k19):
    return dict(U=t,C=(1-.10*f)*t,P99=.99*t,K19=k19,Step=np.where(f>=.05,.99*t,t))


def terms(k,u,f,v,h):
    e = u-h
    return dict(m2=moment(k,e,e),m3=moment(k,e,f,u),m4=moment(k,f,u,f,u),
                P99=moment(k,.99*u-h,.99*u-h),K19=moment(k,v-h,v-h))


def integrated(parts):
    return dict(U=parts["m2"],C=parts["m2"]-.2*parts["m3"]+.01*parts["m4"],
                P99=parts["P99"],K19=parts["K19"])


def off(t,h,f):
    n = len(t)
    e = t-h
    return e**2-.2*e*t*(f.sum(0)-f)/(n-1)+.01*t**2*((f*f).sum(0)-f*f)/(n-1)


def decision(lo,hi,same):
    if same:
        return "unchanged"
    return "improve" if hi<0 else "harm" if lo>0 else "insufficient"


def contrast(left,right,index,same=False):
    # b × unit. First square each error (upstream), then average the paired losses.
    d = (left-right).mean(1)
    delta = float(d.mean())
    mc = float(d.std(ddof=1)/math.sqrt(len(d)))
    lo,hi = delta-3*mc,delta+3*mc
    base = right.mean()
    return dict(n=len(d),delta=delta,mcse=mc,lower=lo,upper=hi,
                reduction=float(100*(1-np.sqrt(left.mean()/base))) if base else "NA",
                neg=int((d<0).sum()),pos=int((d>0).sum()),ties=int((d==0).sum()),
                min_d=float(d.min()),min_b=int(index[d.argmin()]),max_d=float(d.max()),
                max_b=int(index[d.argmax()]),verdict=decision(lo,hi,same))


def components(err):
    return float((err.mean(0)**2).mean()),float(err.var(0).mean())


def mechanism(t,h,f):
    e,g = t-h,f*t
    c = (1-.10*f)*t-h
    eg,gg = float((e*g).mean()),float((g*g).mean())
    b,v = components(e)
    bc,vc = components(c)
    lin,quad = -.2*eg,.01*gg
    change = float((c**2-e**2).mean())
    mismatch = float(off(t,h,f).mean())
    fixed = float((((1-.1*f.mean(0))*t-h)**2).mean())
    actual = float((c*c).mean())
    err = max(abs(change-lin-quad),abs(change-(bc-b)-(vc-v)))
    check(err<1e-14,"decomposition")
    unique = f[:,0]
    check((f==unique[:,None]).all(),"f varies by unit")
    star = eg/gg if gg else None
    return dict(f_mean=unique.mean(),f_sd=unique.std(),f05=np.quantile(unique,.05),f50=np.median(unique),
                f95=np.quantile(unique,.95),step_rate=(unique>=.05).mean(),
                t_mean=t.mean(),c_error=c.mean(),rel_u=e.mean()/t.mean() if t.mean() else "NA",
                rel_c=c.mean()/t.mean() if t.mean() else "NA",
                gain_fraction=1-(.10/star-1)**2 if star and star>0 else "NA",e_mean=e.mean(),g_mean=g.mean(),eg=eg,gg=gg,
                linear=lin,quadratic=quad,delta=change,d_bias2=bc-b,d_var=vc-v,
                residual=err,eta_star=eg/gg if gg else "NA",real=actual,mismatch=mismatch,
                fixed=fixed,real_minus_mismatch=actual-mismatch,real_minus_fixed=actual-fixed)


def decompose(loss):
    diff = loss["CA400"]-loss["UB500"]
    terms = (loss["CA400"]-loss["UA400"])+(loss["UA400"]-loss["UA500"])+(loss["UA500"]-loss["UB500"])
    err = float(np.max(abs((diff-terms).mean(1))))
    check(err<1e-14,"budget identity")
    return err


def gap_losses(first,second):
    t,h,f = first[:3]
    v,y,j = second[:3]
    check(np.array_equal(f,j) and (f==f[:,0:1]).all() and (1-.1*f>0).all(),"shared scale")
    def diff(a,b):
        return a[:,:,None]-b[:,None,:]
    raw,target = diff(t,v),diff(h,y)
    adjusted = diff((1-.1*f)*t,(1-.1*f)*v)
    check(np.array_equal(np.sign(raw),np.sign(adjusted)),"gap sign")
    check(raw.shape==(len(t),4,4),"16 combinations")
    # 将每对单元的误差先平方，三个方法对随后等权。
    return np.stack([((score-target)**2).mean((1,2)) for score in
                     (raw,adjusted,diff(.99*t,.99*v))])


def gaps(bank,by_method):
    from itertools import combinations
    order = ["P","S","E"] if bank=="cifar10" else ["P","E","Tn"]
    rows = []
    for a in CONFIG:
        losses = {i+"-"+j:gap_losses(by_method[i][a],by_method[j][a])
                  for i,j in combinations(order,2) if i in by_method and j in by_method}
        if len(losses)==3:
            losses["all"] = np.mean(list(losses.values()),axis=0)
        for pair,(u,c,p) in losses.items():
            for name,right in (("U",u),("P99",p)):
                rows.append(dict(bank=bank,config=a,pair=pair,left="C",right=name,
                    rmse_left=np.sqrt(c.mean()),rmse_right=np.sqrt(right.mean()),
                    **contrast(c[:,None],right[:,None],np.arange(len(c)),np.array_equal(c,right))))
    return rows


def analyze(bank,attr,records):
    check(len(records)==len(CONFIG)*B*4,"missing rows")
    summary,comparisons,omit,diag = [],[],[],[]
    records.sort(key=lambda x:(list(CONFIG).index(x["config"]),x["b"],x["unit"]))
    check([(x["config"],x["b"],x["unit"]) for x in records]==
          [(a,b,u) for a in CONFIG for b in range(B) for u in UNITS],"coverage")
    def col(name,i):
        return np.array([x[name] for x in records],dtype=float).reshape(len(CONFIG),B,4)[i]
    data = {}
    for i,a in enumerate(CONFIG):
        t,h,f,v = [col(name,i) for name in ("t","h","floor_count","k19")]
        f /= Q
        check(np.all(f==f[:,0:1]) and np.array_equal(h,col("h",0)),"sharing")
        scores = full(t,f,v)
        data[a] = t,h,f,scores,integrated({k:col(k,i) for k in ("m2","m3","m4","P99","K19")})
    index = np.arange(B)
    result = {}
    residual = 0.
    for label,idx in [("all",slice(None))]+[(u,[j]) for j,u in enumerate(UNITS)]:
        key = dict(bank=bank,attr=attr,unit=label)
        for k in KS:
            loss,values,pairs = {},{},[]
            for a,(t,h,f,scores,small) in data.items():
                if k==Q:
                    diag.append(dict(**key,config=a,**mechanism(t[:,idx],h[:,idx],f[:,idx])))
                for name in (scores if k==Q else small):
                    p = name+a
                    values[p] = scores[name][:,idx]
                    err = values[p]-h[:,idx]
                    l = err**2 if k==Q else small[name][:,idx]
                    check(np.isfinite(l).all() and (l>=0).all(),"invalid risk")
                    loss[p] = l
                    b,v = components(err) if k==Q else ("NA","NA")
                    summary.append(dict(**key,config=a,k=k,score=name,n=B,mse=l.mean(),
                                        rmse=np.sqrt(l.mean()),bias2=b,var=v))
                    if name!="U":
                        pairs.append((p,"U"+a))
                    if name not in ("U","C"):
                        pairs.append(("C"+a,p))
            residual = max(residual,decompose(loss))
            pairs.extend([("CA400",s+a) for s in ("U","C") for a in list(CONFIG)[1:]])
            pairs.extend([("UA400","UB500"),("UA400","UA500"),("UA500","UB500")])
            if k==Q:
                pairs.append(("StepA400","UB500"))
            for x,y in pairs:
                same = (x,y)!=("CA400","UB500") and np.array_equal(values[x],values[y]) and np.array_equal(loss[x],loss[y])
                stat = contrast(loss[x],loss[y],index,same)
                comparisons.append(dict(**key,k=k,left=x,right=y,**stat))
                if (bank,attr,label,k,x,y)!=("cifar10","P","all",Q,"CA400","UB500"):
                    continue
                result = stat
                for kind,ids in (("block",range(B//CHUNK)),("unit",UNITS)):
                    for j in ids:
                        keep = index[index//CHUNK!=j] if kind=="block" else index
                        cols = np.array(UNITS)!=j if kind=="unit" else slice(None)
                        def subset(z):
                            return z[keep][:,cols]
                        s = contrast(subset(loss[x]),subset(loss[y]),keep)
                        omit.append(dict(kind=kind,omitted=j,**s,
                            sign_change=int(np.sign(s["delta"])!=np.sign(stat["delta"])),
                            decision_change=int(s["verdict"]!=stat["verdict"])))
    return (summary,comparisons,omit,diag),result,data,residual
