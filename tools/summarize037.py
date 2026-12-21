"""037 仅依赖标准库。核验公开表及判据，不访问本地实验缓存。"""
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
F = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"reports/037"
N = 2048
UNITS = dict(cifar10=("18","19","20","21"),qnli=("18","19"))
RULES = "U C Step P99 GCal Fmean T_F T_J Cal1 Cal3".split()
CFG = {f"{m}x{r}":(m,r) for m in (32,64,128) for r in (2,3)}
METHODS = {"cifar10":["P","S","E"],"qnli":["P","E","Tn"]}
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


def verify():
    checks = json.loads((F/"checks.json").read_bytes())
    lock = checks["frozen"]
    require(seal(lock)==checks["lock_sha256"] and lock["forecast"]=="562356ab5b990dc1a495054c577b80b84fd62b60706971e44fbb9b33f9acd0ad","lock")
    require(lock["tests"]==seal(checks["tests"]) and checks["tests"]["scripts"]==lock["scripts"],"tests")
    task = ROOT/"reports/037/TASK.md"
    require(lock["task"]==digest(task if task.is_file() else ROOT/"CODEX_NEXT.md"),"task")
    for path,value in lock["history"].items():
        require(digest(ROOT/path)==value,path)
    for key in ("scripts","dependencies"):
        for path,value in lock[key].items():
            require(digest(ROOT/"tools"/path)==value,path)
    files = {f"repeat_{b}_{a}.csv" for b in METHODS for a in CFG}
    require(set(checks["files"])==files|{"history.txt","summary.csv","forecast.json","theory.json","gains.csv","mae.csv","replica.csv","bias.csv","did.csv",
                                   "comparison.csv","leave_one.csv"},"artifacts")
    for p,h in checks["files"].items():
        require(digest(F/p)==h,p)
    require(not checks["failed"] and lock["appendix"]==digest(F/"history.txt"),"complete")
    for stage in ("candidate","reference"):
        rec = checks[stage]
        require(seal(rec)==checks[stage+"_sha256"] and rec["lock"]==seal(lock) and not rec["failed"],stage)
        for bank,attrs in METHODS.items():
            blocks = rec["done"][bank]
            binding = blocks["binding"]
            audit = checks["audits"][bank]
            require(len(set(blocks["blocks"]))==64 and binding["files"]==seal(lock["inputs"][bank])
                    and binding["lock"]==seal(lock) and binding["scripts"]==seal(lock["scripts"])
                    and binding["inputs"]==seal(audit["inputs"]) and set(binding["attrs"])==set(attrs)
                    and binding["units"]==list(map(int,UNITS[bank])) and not audit["inputs"]["failed"],"binding")
            require(binding["config"]==[[a,m,r] for a,(m,r) in CFG.items()] and
                    len(audit["endpoint"])==14 and all(z["stats"]<=1e-11 and z["integrated"]<=1e-9 for z in audit["endpoint"]) and
                    audit["inputs"]["finite"] and audit["inputs"]["matched"],"endpoint")
            if stage=="reference":
                require(binding==dict(checks["candidate"]["done"][bank]["binding"],
                                      candidate=checks["candidate_sha256"]),"phase order")
    for key in ("theory","forecast"):
        require(lock[key]==digest(F/(key+".json")),key)
    require(lock["budget"]["config"]=={a:list(cfg) for a,cfg in CFG.items()} and
            lock["budget"]["reads"]==[64,96,128,192,256,384],"budget")
    return checks["results"]["primary"]



def distribution(v,ids):
    mu = avg(v)
    se = math.sqrt(variance(v)/(len(v)-1))
    lo,hi = mu-3*se,mu+3*se
    return dict(n=len(v),mean=mu,mcse=se,lower=lo,upper=hi,
                sign="negative" if hi<0 else "positive" if lo>0 else "uncertain",
                neg=sum(x<0 for x in v),pos=sum(x>0 for x in v),ties=v.count(0),
                minimum=min(v),maximum=max(v),min_b=ids[v.index(min(v))],max_b=ids[v.index(max(v))])


def relative(t,d):
    x,y = math.fsum(t),math.fsum(d)
    if not x:
        return "NA","NA"
    if x in t:
        return y/x,"NA"
    leave = [(y-b)/(x-a) for a,b in zip(t,d)]
    return y/x,math.sqrt((len(t)-1)*variance(leave))


def records(bank,gains):
    groups,refs,floors={},{},{}
    for cfg,(m,r) in CFG.items():
        table=index(f"repeat_{bank}_{cfg}","attr unit b",N*3*len(UNITS[bank]))
        shared=[gains.pop((bank,cfg,str(b))) for b in range(N)]
        floors[cfg]=avg([int(z["floor_count"]) for z in shared])/2000
        for a in METHODS[bank]:
            for u in UNITS[bank]:
                rows=groups[a,u,cfg]=[]
                for b,z in enumerate(shared):
                    row=table.pop((a,u,str(b)))
                    require(row["bank"]==bank and row["config"]==cfg and
                            tuple(int(row[k]) for k in ("m","r","reads"))==(m,r,m*r) and
                            (int(z["m"]),int(z["r"]))==(m,r),"budget")
                    require(all(z[k]==row[k] for k in ("floor_count","nonpos","equal","fallback","cal_fallback")),"shared")
                    require(all(0<=int(row[k])<=2000 for k in ("floor_count","nonpos","equal","h_floor",
                            "h_equal","h_nonpos","clip","tf_clip","tj_clip","h_clip")),"count")
                    h=tuple(row[k] for k in ("H","h_floor","h_equal","h_nonpos","h_clip"))
                    require(refs.setdefault((a,u,b),h)==h,"H")
                    t=float(row["U"])
                    f=int(row["floor_count"])/2000
                    c=float(z["chat"])
                    close(c,float(z["w_mean"])*(m-3)/(m-1))
                    require((0<=c<1)==(z["cal_fallback"]=="none"),"noise")
                    x=t/float(z["floor_G"]) if z["fallback"]=="none" else t
                    y=t/float(z["G"]) if 0<=c<1 else t
                    w=y-y**3*float(z["J"])/float(z["G"]) if 0<=c<1 else t
                    fm=t*(1+(1-t*t)/(2*m-2))
                    for k,v in zip(("gc","c1","c3","fm"),(x,y,w,fm)):
                        close(row[k+"_clip"],int(abs(v)>1))
                    for k,v in zip(("GCal","Cal1","Cal3","Fmean","C","Step","P99"),
                                   (x,y,w,fm,t*(1-.1*f),.99*t if f>=.05 else t,.99*t)):
                        close(row[k],min(1,max(-1,v)))
                    v={k:float(row[k]) for k in RULES+["H"]}
                    require(all(-1<=x<=1 for x in v.values()),"bounds")
                    rows.append(v)
    return groups,floors


def profile(t,h):
    x=[[a-b for a,b in zip(v,u)] for v,u in zip(t,h)]
    err=list(map(avg,zip(*x)))
    mean=list(map(avg,zip(*t)))
    rel,se=relative(mean,err)
    loss=list(map(avg,zip(*[[w*w for w in v] for v in x])))
    mse=avg(loss)
    bias=avg([avg(v)**2 for v in x])
    var=avg(list(map(variance,x)))
    close(mse,bias+var)
    return dict(t_mean=avg(mean),h_mean=avg(list(map(avg,h))),**distribution(err,range(len(err))),
                rel=rel,jack_se=se,bias2=bias,var=var,mse=mse,rmse=math.sqrt(mse))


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
    return "confirm" if z["lower"]>0 else "refute" if z["upper"]<0 else "insufficient"


def main():
    primary=verify()
    forecast=json.loads((F/"forecast.json").read_bytes())["points"]
    gains=index("gains","bank config b",24576)
    summary=index("summary","bank attr unit config score",1440)
    pairs=index("comparison","bank attr unit left_cfg left right_cfg right",732)
    replica=index("replica","bank attr unit m score",720)
    did=index("did","bank attr unit m",72)
    leave=index("leave_one","kind omitted",68)
    bias=index("bias","bank config model",60)
    mae=index("mae","bank model",15)
    combined={}
    for bank,attrs in METHODS.items():
        groups,floors=records(bank,gains)
        units=UNITS[bank]
        distances={}
        for a in attrs:
            for u in ("all",*units):
                key=(bank,a,u)
                cols=units if u=="all" else (u,)
                def get(cfg,s):
                    return [[v[s] for v in groups[a,i,cfg]] for i in cols]
                h=get("32x2","H")
                scores={(cfg,s):get(cfg,s) for cfg in CFG for s in RULES}
                for (cfg,s),t in scores.items():
                    p=profile(t,h)
                    compare(summary.pop(key+(cfg,s)),dict(**p,floor=floors[cfg]))
                    if (a,u,s)==("P","all","U"):
                        obs=p["rel"]*100
                        pred=dict(forecast[bank][cfg],zero=0.)
                        ranks=sorted(abs(obs-w) for w in pred.values())
                        for k,w in pred.items():
                            d=abs(obs-w)
                            distances.setdefault(k,[]).append(d)
                            compare(bias.pop((bank,cfg,k)),dict(obs_pct=obs,pred_pct=w,se_pp=100*p["jack_se"],
                                    error_pp=obs-w,abs_pp=d,rank=1+ranks.index(d)))
                for k in list(pairs):
                    if k[:3]==key:
                        l,s,r,t=k[3:]
                        compare(pairs.pop(k),risk(scores[l,s],scores[r,t],h,range(N))[0])
                for m in ("32","64","128"):
                    l,r=m+"x3",m+"x2"
                    diffs={}
                    for s in RULES:
                        y,x=scores[l,s],scores[r,s]
                        z,diffs[s]=risk(y,x,h,range(N))
                        compare(replica.pop(key+(m,s)),dict(**z,floor2=floors[r],floor3=floors[l]))
                        if key+(m,s)!=("cifar10","P","all","64","U"):
                            continue
                        compare(primary,dict(**z,decision=decision(z)))
                        for kind,j in list(leave):
                            ids=[i for i in range(N) if kind!="block" or i//32!=int(j)]
                            def select(v):
                                return [[c[i] for i in ids] for u0,c in zip(cols,v) if kind!="unit" or u0!=j]
                            part=risk(select(y),select(x),select(h),ids)[0]
                            compare(leave.pop((kind,j)),dict(**part,decision=decision(part),
                                    sign_change=int(part["delta"]*z["delta"]<0),
                                    decision_change=int(decision(part)!=decision(z))))
                    compare(did.pop(key+(m,)),distribution([i-j for i,j in zip(diffs["GCal"],diffs["U"])],range(N)))
        means={k:avg(w) for k,w in distances.items()}
        for k,w in means.items():
            compare(mae.pop((bank,k)),dict(mae_pp=w,rank=1+sorted(means.values()).index(w)))
            combined.setdefault(k,[]).append(w)
        del groups
    means={k:avg(v) for k,v in combined.items()}
    for k,w in means.items():
        compare(mae.pop(("equal",k)),dict(mae_pp=w,rank=1+sorted(means.values()).index(w)))
    require(not any((summary,pairs,replica,did,leave,bias,mae,gains)),"full coverage")
    print(dict(checks=tests,max_abs=errors_global,primary=primary["decision"],n=N))


if __name__=="__main__":
    main()
