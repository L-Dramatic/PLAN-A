"""038 仅依赖标准库。核验公开表及判据，不访问本地实验缓存。"""
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
F = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"reports/038"
N = 512
UNITS = dict(cifar10=("22","23"),qnli=("18","19"))
sys.path.insert(0,str(ROOT/"tools"))
from recompute038 import RULES,replay
CFG = {f"{m}x{r}":(m,r) for m in (32,64) for r in (2,3)}
METHODS = {"cifar10":["P","E"],"qnli":["P","Tn"]}
tests = 0
errors_global = dict(ordinary=0.,percent=0.)


def require(ok,description):
    global tests
    tests += 1
    if not ok:
        raise ValueError(str(description))


def close(x,y,category="ordinary"):
    if x=="NA" or y=="NA":
        require(x==y,(x,y))
        return
    error = abs(float(x)-float(y))
    errors_global[category] = max(errors_global[category],error)
    require(error<(1e-10 if category=="percent" else 1e-13),(x,y,error))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seal(obj):
    return hashlib.sha256((json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()).hexdigest()


def index(name,keys,n):
    with (F/(name+".csv")).open(encoding="utf8",newline="") as f:
        rows = list(csv.DictReader(f))
    result = {tuple(x[k] for k in keys.split()):x for x in rows}
    require(len(rows)==len(result)==n,name)
    return result


def avg(v):
    return math.fsum(v)/len(v)


def variance(x):
    mu = avg(x)
    return avg([(z-mu)**2 for z in x])


def compare(row,expected):
    for key,value in expected.items():
        if isinstance(value,str):
            require(row[key]==value,(key,value,row))
        else:
            close(row[key],value,"percent" if key in ("change_pct","shift","obs_pct","se_pp","abs_pp","error_pp","mae_pp") else "ordinary")


def distribution(v,ids):
    mu = avg(v)
    se = math.sqrt(variance(v)/(len(v)-1))
    lo,hi = mu-3*se,mu+3*se
    return dict(n=len(v),mean=mu,mcse=se,lower=lo,upper=hi,
                sign="negative" if hi<0 else "positive" if lo>0 else "uncertain",
                neg=sum(x<0 for x in v),pos=sum(x>0 for x in v),ties=v.count(0),
                minimum=min(v),maximum=max(v),min_b=ids[v.index(min(v))],max_b=ids[v.index(max(v))])


def profile(t,h):
    x=[[a-b for a,b in zip(v,u)] for v,u in zip(t,h)]
    err=list(map(avg,zip(*x)))
    mean=list(map(avg,zip(*t)))
    loss=list(map(avg,zip(*[[w*w for w in v] for v in x])))
    mse=avg(loss)
    bias=avg([avg(v)**2 for v in x])
    var=avg(list(map(variance,x)))
    close(mse,bias+var)
    return dict(t_mean=avg(mean),h_mean=avg(list(map(avg,h))),**distribution(err,range(len(err))),
                bias2=bias,var=var,mse=mse,rmse=math.sqrt(mse))


def risk(y,x,h,ids):
    diff=[]
    shifts=[]
    a2=b2=va=vb=ds=cov=0
    cross=[0]*4
    for t,u,v in zip(y,x,h):
        a=[i-j for i,j in zip(t,v)]
        b=[i-j for i,j in zip(u,v)]
        a2+=avg(a)**2
        b2+=avg(b)**2
        va+=variance(a)
        vb+=variance(b)
        ds+=variance(t)-variance(u)
        shifts.append([i-j for i,j in zip(t,u)])
        mu=avg(v)
        cov+=avg([p*(q-mu) for p,q in zip(shifts[-1],v)])
        diff.append([i*i-j*j for i,j in zip(a,b)])
    d=list(map(avg,zip(*diff)))
    l,r=[],[]
    for yy,xx,hh in zip(zip(*y),zip(*x),zip(*h)):
        a=avg([i-j for i,j in zip(yy,hh)])
        b=avg([i-j for i,j in zip(xx,hh)])
        l.append(a)
        r.append(b)
        cross[3 if not a*b else 2 if a*b>0 else 0 if a>0 else 1]+=1
    n=len(h)
    drift=avg(list(map(avg,shifts)))
    left,right=math.sqrt((a2+va)/n),math.sqrt((b2+vb)/n)
    z=distribution(d,ids)
    gap=z.pop("mean")
    close(gap,(a2-b2+va-vb)/n)
    close((va-vb)/n,(ds-2*cov)/n)
    z.update(delta=gap,d_bias2=(a2-b2)/n,d_var=(va-vb)/n,d_score_var=ds/n,minus2cov=-2*cov/n,
             drift=drift,shift=gap/(2*drift) if drift else "NA",rmse_left=left,rmse_right=right,
             signed_left=avg(l),signed_right=avg(r),neg_pos=cross[0],pos_neg=cross[1],same=cross[2],zero=cross[3],
             change_pct=100*(left/right-1) if right else "NA",
             verdict="unchanged" if x==y else "harm" if z["lower"]>0 else
                     "improve" if z["upper"]<0 else "insufficient")
    return z,d


def decision(z):
    if z["verdict"]=="unchanged":
        return "unchanged"
    return "confirm" if z["upper"]<0 else "refute" if z["lower"]>0 else "insufficient"


def verify():
    doc=json.loads((F/"checks.json").read_bytes())
    lock=doc["frozen"]
    require(doc["lock_sha256"]==seal(lock) and not doc["failed"],"lock")
    require(lock["tests"]==seal(doc["tests"]) and doc["tests"]["scripts"]==lock["scripts"],"tests")
    task=ROOT/"reports/038/TASK.md"
    require(lock["task"]==digest(task if task.exists() else ROOT/"CODEX_NEXT.md"),"task")
    for k,h in lock["history"].items():
        require(digest(ROOT/k)==h,k)
    for k,h in {**lock["scripts"],**lock["dependencies"]}.items():
        require(digest(ROOT/"tools"/k)==h,k)
    for path,h in doc["files"].items():
        require(digest(F/path)==h,path)
    require(lock["appendix"]==digest(F/"history.txt"),"history")
    budget=lock["budget"]
    require(budget["config"]=={k:list(v) for k,v in CFG.items()} and budget["reads"]==[64,96,128,192]
            and budget["B"]==N and budget["chunk"]==16 and budget["Q"]==2000 and
            all(not budget[k] for k in ("training","paid","attribution","downloads")),"budget")
    for stage in ("candidate","reference"):
        phase=doc[stage]
        require(phase["lock"]==seal(lock) and seal(phase)==doc[stage+"_sha256"] and not phase["failed"],stage)
        for b,attrs in METHODS.items():
            rec=phase["done"][b]
            v=rec["binding"]
            require(len(set(rec["blocks"]))==32 and v["inputs"]==seal(doc["inputs"][b])
                    and v["scripts"]==seal(lock["scripts"]) and v["files"]==seal(lock["inputs"][b])
                    and v["lock"]==seal(lock) and v["config"]==budget["config"] and v["bank"]==b
                    and set(v["attrs"])==set(attrs) and v["units"]==list(map(int,UNITS[b]))
                    and v["prior"]==(None if stage=="candidate" else doc["candidate_sha256"]),"binding")
    return doc["primary"]


def pooling(bank,a,scores,h,pooled,constants):
    key=bank,a
    def flatten(v):
        return [x for u in v for x in u]
    def losses(t,y):
        return [(x-w)**2 for x,w in zip(t,y,strict=True)]
    target=flatten(h)
    for s in RULES:
        t=[x for c in CFG for x in flatten(scores[c,s])]
        compare(pooled.pop(key+(s,)),dict(count=len(t),rmse=math.sqrt(avg(losses(t,target*4))),
                                        outside=sum(abs(x)>1 for x in t)))
    for label,fn in [("fit_all",lambda c:"all"),("fit_r",lambda c:c[-1]),("fit_cfg",lambda c:c)]:
        loss=[]
        outside=0
        for group in sorted(set(map(fn,CFG))):
            sel=[c for c in CFG if fn(c)==group]
            t=[x for c in sel for x in flatten(scores[c,"Orig"])]
            y=target*len(sel)
            denom=math.fsum(x*x for x in t)
            if not denom:
                compare(constants.pop(key+(label,group)),dict(count=len(t),k="NA",outside="NA",rmse="NA"))
                continue
            k=math.fsum(x*w for x,w in zip(t,y))/denom
            fit=[k*x for x in t]
            ls=losses(fit,y)
            count=sum(abs(x)>1 for x in fit)
            compare(constants.pop(key+(label,group)),dict(count=len(t),k=k,outside=count,rmse=math.sqrt(avg(ls))))
            loss.extend(ls)
            outside+=count
        valid=len(loss)==4*len(target)
        compare(pooled.pop(key+(label,)),dict(count=len(target)*4,rmse=math.sqrt(avg(loss)) if valid else "NA",
                                               outside=outside if valid else "NA"))


def main():
    primary=verify()
    prefix="bank attr unit "
    rows=index("repeat",prefix+"config b",16384)
    refs=index("reference",prefix+"b",4096)
    endpoints=index("endpoints",prefix+"config b",80)
    summary=index("summary",prefix+"config score",480)
    pairs=index("comparison",prefix+"config left right",720)
    replica=index("replica",prefix+"m score",72)
    comp=index("components","bank attr config",16)
    did=index("did",prefix+"m",3)
    cross=index("cross",prefix+"m",3)
    leave=index("leave_one","kind omitted",34)
    pooled=index("pooled","bank attr score",48)
    constants=index("constants","bank attr fit group",28)
    shared={}
    for is_ref,items in [(True,refs),(False,rows)]:
        for row in items.values():
            bank,a,u,b=[row[k] for k in ("bank","attr","unit","b")]
            cfg="H" if is_ref else row["config"]
            m,r=(dict(cifar10=(300,35),qnli=(400,15))[bank] if is_ref else CFG[cfg])
            require((int(row["m"]),int(row["r"]))==(m,r),"shape")
            if b in ("0","511"):
                ep=endpoints.pop((bank,a,u,cfg,b))
                require(max(float(ep[k]) for k in ("author","ordinary"))<=1e-11 and
                        float(ep["integral"])<=1e-9,"endpoint")
            compare(row,replay(row,is_ref))
            z=tuple(row[k] for k in ("floor","equal","nonpos","tiny","negative","chat","lam","y_ties","y_tied_queries"))
            require(shared.setdefault((bank,cfg,b),z)==z,"shared")
            require(all(0<=int(row[k])<=2000 for k in ("floor","equal","nonpos","tiny","negative","clip",
                      "x_tied_queries","y_tied_queries")),"counts")
            if is_ref:
                close(row["H"],row["Orig"])
            else:
                ref=refs[bank,a,u,b]
                require(row["H"]==ref["H"] and row["theta_H"]==ref["theta"] and int(row["reads"])==m*r,"pair")
    ids=range(N)
    for bank,attrs in METHODS.items():
        units=UNITS[bank]
        for a in attrs:
            for unit in ("all",*units):
                key=bank,a,unit
                cols=units if unit=="all" else (unit,)
                def get(c,s):
                    return [[float((rows[bank,a,u,c,str(i)] if c else refs[bank,a,u,str(i)])[s])
                             for i in ids] for u in cols]
                h,th=get(None,"H"),get(None,"theta")
                scores={(cfg,s):get(cfg,s) for cfg in CFG for s in RULES+["theta"]}
                for (cfg,s),v in scores.items():
                    compare(summary.pop(key+(cfg,s)),profile(v,th if s=="theta" else h))
                if unit=="all":
                    pooling(bank,a,scores,h,pooled,constants)
                    for cfg in CFG:
                        d={k:avg(list(map(avg,get(cfg,k)))) for k in ("N","K","s","p","theta","F","chat","Orig","Ratio","mult_Ratio")}
                        z=[rows[bank,a,u,cfg,str(b)] for u in units for b in ids]
                        d.update(move=d["Ratio"]-d["Orig"],scale=avg([float(x["G0"])/float(x["G"]) for x in z])
                                 if all(x["G"]!="NA" for x in z) else "NA",
                                 s_H=avg(list(map(avg,get(None,"s")))),F_H=avg(list(map(avg,get(None,"F")))),H=avg(list(map(avg,h))))
                        compare(comp.pop((bank,a,cfg)),d)
                for cfg in CFG:
                    choices={("Ratio",s) for s in RULES if s!="Ratio"}|{(s,"Orig") for s in RULES if s!="Orig"}
                    for s,t in choices:
                        y,x=scores[cfg,s],scores[cfg,t]
                        res=risk(y,x,h,ids)[0]
                        compare(pairs.pop(key+(cfg,s,t)),res)
                        if key+(cfg,s,t)!=("cifar10","P","all","64x3","Ratio","Orig"):
                            continue
                        compare(primary,dict(**res,decision=decision(res)))
                        for kind,j in list(leave):
                            keep=[b for b in ids if kind!="block" or b//16!=int(j)]
                            def sub(v):
                                return [[arr[b] for b in keep] for i,arr in zip(cols,v) if kind!="unit" or i!=j]
                            part=risk(sub(y),sub(x),sub(h),keep)[0]
                            compare(leave.pop((kind,j)),dict(**part,decision=decision(part),
                                    decision_change=int(decision(part)!=decision(res))))
                for m in ("32","64"):
                    ds={}
                    for s in ("theta","Orig","Ratio"):
                        d,ds[s]=risk(scores[m+"x3",s],scores[m+"x2",s],th if s=="theta" else h,ids)
                        compare(replica.pop(key+(m,s)),d)
                    if (bank,a,m)==("cifar10","P","64"):
                        compare(did.pop(key+(m,)),distribution([v-w for v,w in zip(ds["Ratio"],ds["Orig"])],ids))
                        compare(cross.pop(key+(m,)),risk(scores["64x3","Ratio"],scores["64x2","Orig"],h,ids)[0])
    require(not any((endpoints,summary,pairs,replica,comp,did,cross,leave,pooled,constants)),"coverage")
    print(dict(checks=tests,max_abs=errors_global,primary=primary["decision"],n=N))


if __name__=="__main__":
    main()
