"""仅用 Python 标准库和公开表复核 032。既不加载实验代码，也不写文件。"""
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
F = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"reports/032"
N = 2048
ARMS = ("W","L","N")
tests = 0
errors = {"general":0.0,"loss":0.0,"derived":0.0}


def require(ok,label):
    global tests
    tests += 1
    if not ok:
        raise ValueError(str(label))


def close(x,y,loss=False):
    if x=="NA" or y=="NA":
        require(x==y,(x,y))
        return
    delta = abs(float(x)-float(y))
    category = "derived" if loss==2 else "loss" if loss else "general"
    errors[category] = max(errors[category],delta)
    require(delta<=(1e-9 if loss==2 else 1e-22 if loss else 1e-13),(x,y,delta))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def seal(obj):
    return hashlib.sha256((json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()).hexdigest()


def read(name):
    return json.loads((F/(name+".json")).read_bytes())


def rows(name):
    with (F/(name+".csv")).open(encoding="utf8",newline="") as stream:
        yield from csv.DictReader(stream)


def avg(v):
    return math.fsum(v)/len(v)


def variance(v):
    mu = avg(v)
    return avg([(a-mu)**2 for a in v])


def d_theory(R,m,r):
    # 动态增加一个槽位，按各物理编号已占槽数的分拆合并，独立于计划生成器。
    dist = {():1}
    for _ in range(r):
        new = {}
        for pattern,number in dist.items():
            counts = list(pattern)+[0]*(R-len(pattern))
            for j in range(R):
                tmp = counts.copy()
                tmp[j] += 1
                key = tuple(sorted(filter(bool,tmp)))
                new[key] = new.get(key,0)+number
        dist = new
    weights = {}
    for pattern,n in dist.items():
        d = sum(math.comb(k,2) for k in pattern)
        weights[d] = weights.get(d,0)+n
    K = R**r
    require(sum(weights.values())==K,"pattern weights")
    mean = sum(k*v for k,v in weights.items())/K
    var = sum((k-mean)**2*v for k,v in weights.items())/K
    # 每个阈值以上的格点数之和即 D，直接积分平移的跳变。
    thresholds = [sum(v for k,v in weights.items() if k<j)*m for j in range(1,math.comb(r,2)+1)]
    steps = sorted({0,K,*[v%K for v in thresholds]})
    L = 0
    for lo,hi in zip(steps,steps[1:]):
        D = sum(m-math.ceil((a-lo)/K) for a in thresholds)
        L += (hi-lo)*(D-m*mean)**2/K
    return dict(mean=m*mean,W=m*var,L=L)


UNITS = list("2345")
KEYS = [a+c for a in ARMS for c in "AB"]
KS = [100,500,2000]


def prediction(fc,R):
    for c,m,r in [("A",250,2),("B",100,5)]:
        d = d_theory(R,m,r)
        for k in d:
            close(d[k],fc["D"][c][k])
        for k in map(str,KS):
            for u in UNITS:
                v = fc["units"][u]
                require(v["err"]<=1e-11,"Pearson")
                term = v["terms"][k]
                U = v["g"]**2+(v["g2"]-v["g"]**2)*(2000-int(k))/(int(k)*1999)
                close(term["U"],U)
                close(term[c],U*(d["W"]-d["L"])*(R/(R-1)/500/(r-1))**2)
                close(term["J"],term["A"]-term["B"])
            for name in ("U","A","B","J"):
                close(fc["pooled"][k][name],avg([fc["units"][u]["terms"][k][name] for u in UNITS]))


def records(fc):
    data,counts = {},{}
    for row in rows("repeat"):
        bank,c,a,u,b = (row[k] for k in "bank config arm unit b".split())
        key = (bank,a+c,u)
        v = data.setdefault(key,[])
        require(len(v)==int(b) and u in UNITS and a+c in KEYS,key)
        R = {"cifar10":40,"qnli":20}[bank]
        m,r = (250,2) if c=="A" else (100,5)
        require((m,r,R)==tuple(int(row[k]) for k in ("m","r","R")),"design")
        close(row["c"],1/r-(1/R if a=="N" else 0))
        target,z,s,o = (float(row[k]) for k in ("target","z","s","o"))
        close(fc[bank]["units"][u]["truth"],target)
        close(float(row["score"])-target,z)
        close((2000*z*z-s)/1999,o)
        require(s>=z*z-1e-15 and 0<=int(row["clip"])<=2000,"moments")
        fields = tuple(int(row[k]) for k in "D duplicate distinct repeated floor nonpos".split())
        d,du,n,rep,f,neg = fields
        require(0<=rep<=du<=d<=m*math.comb(r,2) and 0<n<=m and 0<=neg<=f<=2000 and
                (a!="N" or d==0) and (r!=2 or d==du==rep),"counts")
        require(counts.setdefault((bank,c,a,b),fields)==fields,"shared observations")
        require(counts.setdefault((bank,c,b),n)==n,"shared positions")
        v.append((z,s,o))
    require(len(data)==48 and all(len(v)==N for v in data.values()),"coverage")
    return data


def sub(x,y):
    return [a-b for a,b in zip(x,y,strict=True)]


def pool(arrays):
    return [avg(t) for t in zip(*arrays,strict=True)]


def interval(row,v=None,loss=False):
    n = int(row["n"])
    if v is not None:
        require(n==len(v),"n")
        mean = avg(v)
        se = math.sqrt(variance(v)/(n-1))
        if "minimum" in row:
            for key,f,idx in (("minimum",min,"min_b"),("maximum",max,"max_b")):
                close(f(v),row[key],loss)
                require(int(row[idx])==v.index(f(v)),(idx,row))
            require([sum(x<0 for x in v),sum(x>0 for x in v),v.count(0)]==
                    [int(row[k]) for k in ("negative","positive","ties")],row)
    else:
        require(n==N,"panel n")
        mean = float(row["total"])/n
        se = math.sqrt((float(row["squares"])/n-mean**2)/(n-1))
        close(mean,float(row["left"])-float(row["right"]))
        close(row["reduction"],100*(1-math.sqrt(float(row["left"])/float(row["right"]))),2)
        require(sum(int(row[k]) for k in ("negative","positive","ties"))==n,"panel counts")
    lo,hi = mean-3*se,mean+3*se
    for k,x in dict(mean=mean,se=se,lower=lo,upper=hi).items():
        close(row[k],x,loss)
    require(row["sign"]==("negative" if hi<0 else "positive" if lo>0 else "uncertain"),row)
    return lo,hi


def paired(row,x,y):
    close(row["left"],avg(x))
    close(row["right"],avg(y))
    close(row["reduction"],100*(1-math.sqrt(avg(x)/avg(y))),2)
    interval(row,sub(x,y))


def interactions(w,l,terms):
    j = sub(w,l)
    p,h = (terms[k]["J"] for k in ("500","2000"))
    return dict(W=w,L=l,J=j,zero=[p*p-2*p*x for x in j],
                simple=[(p-h)*(p+h-2*x) for x in j])


def gate(series,get):
    ends = {k:interval(get(k),v,k in ("zero","simple")) for k,v in series.items()}
    w,l = ends["W"],ends["L"]
    if w[0]>0 and l[1]<0:
        return "retain"
    if w[1]<0 or l[0]>0:
        return "stop"
    return "insufficient"


def verify():
    checks = read("checks")
    lock = checks["frozen"]
    for name,h in checks["files"].items():
        require(digest(F/name)==h,name)
    require(seal(lock)==checks["lock_sha256"]==read("forecast")["lock"],"lock")
    pin = checks["score_seal"]["pin"]
    require(pin["forecast"]==checks["files"]["forecast.json"] and pin["lock"]==seal(lock)
            and not checks["score_seal"]["failed"] and checks["score_sha256"]==seal(checks["score_seal"]),"pin")
    for k,h in {**lock["scripts"],**lock["dependencies"]}.items():
        require(digest(ROOT/"tools"/k)==h,k)
    for k,h in lock["history"].items():
        require(digest(ROOT/k)==h,k)
    task = ROOT/"reports/032/TASK.md"
    require(digest(task if task.exists() else ROOT/"CODEX_NEXT.md")==lock["task"],"task")
    fc = read("forecast")["banks"]
    data = records(fc)
    def index(name,fields,count):
        items = list(rows(name))
        d = {tuple(r[k] for k in fields.split()):r for r in items}
        require(len(d)==len(items)==count,name)
        return d
    summaries = index("summary","bank unit k arm config",180)
    contrasts = index("comparison","bank unit k kind contrast",260)
    omit = index("leave_one","bank axis omit stat",656)
    panels = index("panels","bank h arm",768)
    decisions = {}
    for bank,R in [("cifar10",40),("qnli",20)]:
        require(seal(checks["inputs"][bank])==pin["inputs"][bank]==fc[bank]["inputs"],"receipt")
        prediction(fc[bank],R)
        counts = [0,0,0,0]
        for j in range(128):
            w,l,n = group = [panels[bank,str(j),a] for a in ARMS]
            for row in group:
                interval(row)
            for i,x in enumerate([l,n]):
                counts[2*i] += float(w["mean"])>0>float(x["mean"])
                counts[2*i+1] += float(w["lower"])>0>float(x["upper"])
        unit_diffs,summary = {},{}
        for unit in UNITS+["all"]:
            members = UNITS if unit=="all" else [unit]
            def comp(kind,contrast,k=500):
                return contrasts[bank,unit,str(k),kind,contrast]
            risks,diag,cross = {},{},{}
            for key in KEYS:
                vs = [data[bank,key,i] for i in members]
                if unit!="all":
                    z,s,o = zip(*vs[0])
                    bias = avg(z)
                    mu2 = float(summaries[bank,unit,"2000",*key]["mean_mu2"])
                    require(bias*bias<=mu2+1e-14 and mu2<=avg(s)+1e-14,"bias vector")
                    systematic = (2000*bias*bias-mu2)/1999
                    cov = (2000*variance(z)-avg(s)+mu2)/1999
                    close(cov+systematic,avg(o))
                    fields = dict(mean_e=bias,mean_mu2=mu2,variance=variance(z),bias2=bias**2,
                                  mean_s=avg(s),mean_o=avg(o),systematic=systematic,cov=cov)
                    summary[unit,key] = fields
                else:
                    fields = {t:avg([summary[i,key][t] for i in UNITS]) for t in summary["2",key]}
                ms = pool([[x[1] for x in series] for series in vs])
                mo = pool([[x[2] for x in series] for series in vs])
                diag[key] = [a/500 for a in ms]
                cross[key] = [a*499/500 for a in mo]
                for k in KS:
                    v = risks[key,k] = [a/k+(1-1/k)*b for a,b in zip(ms,mo)]
                    row = summaries[bank,unit,str(k),*key]
                    for field,value in dict(**fields,mse=avg(v),rmse=math.sqrt(avg(v)),n=N).items():
                        close(row[field],value)
                    if k==2000:
                        close(avg(v),fields["variance"]+fields["bias2"])
            for arm in ARMS:
                x,y = arm+"A",arm+"B"
                first = avg(sub(diag[x],diag[y]))*500
                last = avg(sub(risks[x,2000],risks[y,2000]))
                for k in KS:
                    row = comp("delta",arm,k)
                    paired(row,risks[x,k],risks[y,k])
                    if first*last<0:
                        close(row["root"],(last-first)/(last-first/2000),2)
                    else:
                        require(row["root"]=="none",row)
            for name in ("LA-WB","LA-WA","LB-WB","NA-LA","NB-LB","NA-WB"):
                x,y = name.split("-")
                paired(comp("absolute",name),risks[x,500],risks[y,500])
            for kind,col in [("diagonal",diag),("cross",cross)]:
                parts = {a:sub(col[a+"A"],col[a+"B"]) for a in ARMS}
                parts["J"] = sub(parts["W"],parts["L"])
                for a,values in parts.items():
                    interval(comp(kind,a),values)
            terms = fc[bank]["pooled"] if unit=="all" else fc[bank]["units"][unit]["terms"]
            main = interactions(*(sub(risks[a+"A",500],risks[a+"B",500]) for a in "WL"),terms)
            for k in ("J","zero","simple"):
                interval(comp("interaction",k),main[k],k!="J")
            unit_diffs[unit] = main
        result = checks["results"][bank]
        dec = gate(main,result["gate"].__getitem__)
        changes = 0
        for axis,ids in [("block",range(64)),("unit",UNITS)]:
            for j in ids:
                if axis=="block":
                    subset = {k:v[:32*j]+v[32*(j+1):] for k,v in main.items()}
                else:
                    subset = {k:pool([unit_diffs[i][k] for i in UNITS if i!=j]) for k in "WL"}
                def get(k):
                    return omit[bank,axis,str(j),k]
                label = gate(subset,get)
                require(all(get(k)["verdict"]==label for k in subset),"omit")
                if axis=="block":
                    changes += label!=dec
        require(changes==result["changes"] and dec==result["verdict"] and
                result["primary"]==(bank=="cifar10"),"decision")
        decisions[bank] = dict(verdict=dec,changes=changes,WL_WN_point_and_strict=counts)
    print(dict(tests=tests,max_abs=errors,decisions=decisions))


if __name__=="__main__":
    verify()
