"""按查询组精确积分，按重复配对。moment 和 partitions 来自 034 任务书。"""
from freeze034 import Q,B,UNITS,KS,CHUNK,check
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
    return dict(f_mean=f.mean(),f_sd=f.std(),f05=np.quantile(f,.05),f50=np.median(f),
                f95=np.quantile(f,.95),e_mean=e.mean(),g_mean=g.mean(),eg=eg,gg=gg,
                linear=lin,quadratic=quad,delta=change,d_bias2=bc-b,d_var=vc-v,
                residual=err,eta_star=eg/gg if gg else "NA",real=actual,mismatch=mismatch,
                fixed=fixed,real_minus_mismatch=actual-mismatch,real_minus_fixed=actual-fixed)


def analyze(bank,attr,records):
    check(len(records)==2*B*4,"missing rows")
    summary,comparisons,omit,diag = [],[],[],[]
    records.sort(key=lambda x:(x["config"],x["b"],x["unit"]))
    check([(x["config"],x["b"],x["unit"]) for x in records]==
          [(a,b,u) for a in "AB" for b in range(B) for u in UNITS],"coverage")
    def col(name,i):
        return np.array([x[name] for x in records],dtype=float).reshape(2,B,4)[i]
    data = {}
    for i,a in enumerate("AB"):
        t,h,f,v = [col(name,i) for name in ("t","h","floor_count","k19")]
        f /= Q
        check(np.all(f==f[:,0:1]) and np.array_equal(h,col("h",0)),"sharing")
        scores = full(t,f,v)
        data[a] = t,h,f,scores,integrated({k:col(k,i) for k in ("m2","m3","m4","P99","K19")})
    index = np.arange(B)
    result = {}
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
            for x,y in pairs+[("UA","UB"),("CA","UB"),("CA","CB")]:
                same = np.array_equal(values[x],values[y]) and np.array_equal(loss[x],loss[y])
                stat = contrast(loss[x],loss[y],index,same)
                comparisons.append(dict(**key,k=k,left=x,right=y,**stat))
                if (bank,attr,label,k,x,y)!=("cifar10","P","all",Q,"CA","UA"):
                    continue
                result = stat
                for kind,ids in (("block",range(B//CHUNK)),("unit",UNITS)):
                    for j in ids:
                        keep = index[index//CHUNK!=j] if kind=="block" else index
                        cols = np.array(UNITS)!=j if kind=="unit" else slice(None)
                        def subset(z):
                            return z[keep][:,cols]
                        s = contrast(subset(loss[x]),subset(loss[y]),keep,
                                     np.array_equal(subset(values[x]),subset(values[y])))
                        omit.append(dict(kind=kind,omitted=j,**s,
                            sign_change=int(np.sign(s["delta"])!=np.sign(stat["delta"])),
                            decision_change=int(s["verdict"]!=stat["verdict"])))
    return (summary,comparisons,omit,diag),result
