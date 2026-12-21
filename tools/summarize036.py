"""036 仅依赖标准库。核验公开表及判据，不访问本地实验缓存。"""
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
F = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"reports/036"
N = 2048
UNITS = ("14","15","16","17")
CFG = {f"{m}x{r}":(m,r) for m in (40,100,160) for r in (2,3)}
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
            close(row[key],value,"percent" if key=="reduction" else "ordinary")


def verify():
    checks = json.loads((F/"checks.json").read_bytes())
    lock = checks["frozen"]
    require(seal(lock)==checks["lock_sha256"] and lock["forecast"]=="5899d46f8e8108243476b7453cd82b324a4a7dac69f6caeb42fcacf8c8cbe8f8","lock")
    require(lock["tests"]==seal(checks["tests"]) and checks["tests"]["scripts"]==lock["scripts"],"tests")
    task = ROOT/"reports/036/TASK.md"
    require(lock["task"]==digest(task if task.is_file() else ROOT/"CODEX_NEXT.md"),"task")
    for path,value in lock["history"].items():
        require(digest(ROOT/path)==value,path)
    for key in ("scripts","dependencies"):
        for path,value in lock[key].items():
            require(digest(ROOT/"tools"/path)==value,path)
    files = {f"repeat_{b}_{a}.csv" for b in METHODS for a in CFG}
    require(set(checks["files"])==files|{"history.txt","summary.csv","forecast.json","theory.json","gains.csv","mae.csv","direction.csv",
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
                    and binding["units"]==[14,15,16,17] and not audit["inputs"]["failed"],"binding")
            require(binding["config"]==[[a,m,r] for a,(m,r) in CFG.items()] and
                    len(audit["endpoint"])==14 and max(audit["endpoint"])<=1e-11 and
                    audit["inputs"]["finite"] and audit["inputs"]["matched"],"endpoint")
            if stage=="reference":
                require(binding==dict(checks["candidate"]["done"][bank]["binding"],
                                      candidate=checks["candidate_sha256"]),"phase order")
    for key in ("theory","forecast"):
        require(lock[key]==digest(F/(key+".json")),key)
    require(lock["budget"]["config"]=={a:list(cfg) for a,cfg in CFG.items()} and
            lock["budget"]["reads"]==[80,120,200,300,320,480],"budget")
    return checks["results"]["primary"]



def distribution(v,ids):
    mu = avg(v)
    se = math.sqrt(variance(v)/(len(v)-1))
    lo,hi = mu-3*se,mu+3*se
    return dict(n=len(v),mean=mu,mcse=se,lower=lo,upper=hi,
                sign="negative" if hi<0 else "positive" if lo>0 else "uncertain",
                neg=sum(x<0 for x in v),pos=sum(x>0 for x in v),ties=v.count(0),
                minimum=min(v),maximum=max(v),min_b=ids[v.index(min(v))],max_b=ids[v.index(max(v))])


def gate(x,y,ids):
    res = {}
    for tag,z in (("first",x),("second",y),("diff",[b-a for a,b in zip(x,y)])):
        res.update({tag+"_"+k:v for k,v in distribution(z,ids).items()})
    sig = (res["first_sign"],res["second_sign"])
    res["verdict"] = ("confirm" if sig==("negative","positive") else "refute"
                      if sig[0]=="positive" or sig[1]=="negative" else "insufficient")
    return res


def relative(t,d):
    x,y = math.fsum(t),math.fsum(d)
    if not x:
        return "NA","NA"
    if x in t:
        return y/x,"NA"
    leave = [(y-b)/(x-a) for a,b in zip(t,d)]
    return y/x,math.sqrt((len(t)-1)*variance(leave))


def records(bank,gains,used):
    groups,shared,refs = {},{},{}
    for cfg,(m,r) in CFG.items():
        table = index(f"repeat_{bank}_{cfg}","attr unit b",24576)
        for a in METHODS[bank]:
            for u in UNITS:
                rows = groups[a,u,cfg] = []
                for b in range(N):
                    row = table.pop((a,u,str(b)))
                    require(row["bank"]==bank and row["config"]==cfg and
                            tuple(int(row[k]) for k in ("m","r","reads"))==(m,r,m*r),"config")
                    ref = [row[k] for k in ("h","h_floor","h_nonpos","h_clip")]
                    require(refs.setdefault((a,u,b),ref)==ref,"H")
                    counts = tuple(int(row[k]) for k in ("floor_count","nonpos","k19_floor","h_floor","h_nonpos"))
                    j,neg,kf,hf,hn = counts
                    require(0<=neg<=j<=kf<=2000 and 0<=hn<=hf<=2000 and
                            shared.setdefault((cfg,b),counts)==counts,"floors")
                    key = m,r,j
                    meta = gains[key]
                    used.add(key)
                    require(all(meta[k]==row[k] for k in ("c","G","fallback")),"gain")
                    t,h = float(row["t"]),float(row["h"])
                    raw = t if meta["fallback"]!="none" else t/float(meta["G"])
                    s = dict(U=t,C=(1-.1*(j/2000))*t,Step=.99*t if j>=100 else t,P99=.99*t,
                             K19=float(row["K19"]),GCal=min(1.,max(-1.,raw)))
                    f,clips = dict(U=j,K19=kf),dict(U=int(row["clip"]),K19=int(row["k19_clip"]))
                    if (m,r)==(40,2):
                        s["K225"] = float(row["K225"])
                        f["K225"] = int(row["k225_floor"])
                        clips["K225"] = int(row["k225_clip"])
                        require(neg<=f["K225"]<=j,"cap")
                    else:
                        require(all(row[k]=="NA" for k in ("K225","k225_floor","k225_clip")),"absent")
                    mc = int(row["mean_clip"])
                    require(all(0<=n<=2000 for n in [*clips.values(),int(row["h_clip"])]) and
                            all(abs(z)<=1 for z in [*s.values(),h]) and mc==int(abs(raw)>1),"clipping")
                    require(all(float(row[k])==v for k,v in s.items()),"score")
                    rows.append((s,h,f,clips,mc))
    return groups


def validate_direction(dirs,leave,primary,prefix,signed):
    for axis,left,right in [("replica","40x2","40x3"),("cap","40x2","K225"),("rows","40x2","160x2")]:
        x,y = signed[left],signed[right]
        z = gate(list(map(avg,x)),list(map(avg,y)),range(N))
        compare(dirs.pop(prefix+(axis,)),z)
        if prefix+ (axis,)!=("cifar10","P","all","replica"):
            continue
        compare(primary,z)
        for (kind,j),row in leave.items():
            ids = [b for b in range(N) if kind!="block" or b//32!=int(j)]
            ix = [i for i,u in enumerate(UNITS) if kind!="unit" or u!=j]
            def cut(v):
                return [avg([v[b][i] for i in ix]) for b in ids]
            d = gate(cut(x),cut(y),ids)
            sign = lambda v: (v>0)-(v<0)
            for tag in ("first","second","diff"):
                d[tag+"_change"] = int(sign(d[tag+"_mean"])!=sign(z[tag+"_mean"]))
            d["decision_change"] = int(d["verdict"]!=z["verdict"])
            compare(row,d)


def main():
    primary = verify()
    forecast = json.loads((F/"forecast.json").read_bytes())["points"]
    summary = index("summary","bank attr unit config score",1110)
    pairs = index("comparison","bank attr unit config left right",1110)
    dirs = index("direction","bank attr unit axis",90)
    mae = index("mae","bank attr unit model",60)
    leave = index("leave_one","kind omitted",68)
    require(set(leave)=={("unit",u) for u in UNITS}|{("block",str(i)) for i in range(64)},"omissions")
    gains,used = {},set()
    with (F/"gains.csv").open(encoding="utf8",newline="") as fp:
        for row in csv.DictReader(fp):
            key = tuple(int(row[k]) for k in ("m","r","floor_count"))
            require(key not in gains,"duplicate gain")
            gains[key] = row
    for bank,attrs in METHODS.items():
        groups = records(bank,gains,used)
        for attr in attrs:
            for label in (*UNITS,"all"):
                prefix = bank,attr,label
                units = UNITS if label=="all" else [label]
                signed,errors = {},dict(model=[],zero=[],one_percent=[],floor_rule=[])
                for cfg in CFG:
                    cells = [groups[attr,u,cfg] for u in units]
                    risks,values,loss = {},{},{}
                    for name in cells[0][0][0]:
                        xx = [[s[name] for s,_,_,_,_ in col] for col in cells]
                        ee = [[s[name]-h for s,h,_,_,_ in col] for col in cells]
                        values[name] = xx
                        loss[name] = list(zip(*[[e*e for e in col] for col in ee]))
                        err = list(map(avg,zip(*ee)))
                        t = list(map(avg,zip(*xx)))
                        theta,se = relative(t,err)
                        bias = avg([avg(col)**2 for col in ee])
                        var = avg(list(map(variance,ee)))
                        rmse = math.sqrt(avg(list(map(avg,loss[name]))))
                        risks[name] = bias,var,rmse
                        z = distribution(err,range(N))
                        z.update(t_mean=avg(t),h_mean=avg([avg([r[1] for r in col]) for col in cells]),
                                 rel=theta,jack_se=se,bias2=bias,var=var,mse=rmse**2,rmse=rmse)
                        z.update(dict.fromkeys("floor clip_rate mean_clip_rate pred_floor pred_latent pred_relative error_pp abs_error_pp".split(),"NA"))
                        if name in ("U","K19","K225"):
                            z.update(floor=avg([r[2][name] for r in cells[0]])/2000,
                                     clip_rate=avg([avg([r[3][name] for r in col]) for col in cells])/2000)
                        if name=="GCal":
                            z["mean_clip_rate"] = avg([avg([r[4] for r in col]) for col in cells])
                        if name in ("U","K225"):
                            key = cfg if name=="U" else name
                            signed[key] = list(zip(*ee))
                            if bank=="cifar10":
                                p = forecast[key]
                                pred = 1-json.loads((F/"forecast.json").read_bytes())["G_H"]/p["G"]
                                z.update(pred_floor=p["floor"],pred_latent=1-1/p["G"],pred_relative=pred)
                                if theta!="NA":
                                    z.update(error_pp=100*(theta-pred),abs_error_pp=100*abs(theta-pred))
                                    if name=="U":
                                        for tag,q in zip(errors,[pred,0.,.01,p["floor"]/10]):
                                            errors[tag].append(100*abs(theta-q))
                        compare(summary.pop(prefix+(cfg,name)),z)
                    for x,y in [("C","U")]+[("GCal",s) for s in values if s!="GCal"]:
                        d = [avg([a-b for a,b in zip(l,r)]) for l,r in zip(loss[x],loss[y])]
                        z = distribution(d,range(N))
                        bx,vx,l = risks[x]
                        by,vy,r = risks[y]
                        status = "unchanged" if values[x]==values[y] else (
                            "improve" if z["upper"]<0 else "harm" if z["lower"]>0 else "insufficient")
                        z.update(delta=z.pop("mean"),d_bias2=bx-by,d_var=vx-vy,verdict=status,
                                 reduction=100*(1-l/r) if r else "NA")
                        close(z["delta"],bx-by+vx-vy)
                        compare(pairs.pop(prefix+(cfg,x,y)),z)
                if bank=="cifar10":
                    for model,w in errors.items():
                        compare(mae.pop(prefix+(model,)),dict(points=len(w),mae_pp=avg(w) if len(w)==6 else "NA"))
                validate_direction(dirs,leave,primary,prefix,signed)
        del groups
    require(set(gains)==used and not (summary or pairs or dirs or mae),"coverage")
    print(dict(checks=tests,max_abs=errors_global,primary=primary["verdict"],n=N))


if __name__=="__main__":
    main()
