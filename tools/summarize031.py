"""仅用 Python 标准库和公开表复核 031。既不加载实验代码，也不写文件。"""
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
F = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"reports/031"
N = 2048
ARMS = ("W","L","N","N0")
tests = 0
errors = {"general":0.0,"loss":0.0}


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
    category = "loss" if loss else "general"
    errors[category] = max(errors[category],delta)
    require(delta<=(1e-20 if loss else 1e-13),(x,y,delta))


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


def prediction(bank,fc,R,attrs,pairs):
    terms = fc["coeff"]
    old = json.loads((ROOT/"reports"/("028" if R==40 else "030")/"forecast.json").read_bytes())
    for i in attrs:
        close(fc["truth"][i],old["truth"][i]["mean"])
    for c,m,r in [("A",250,2),("B",100,5)]:
        d = d_theory(R,m,r)
        for k in d:
            close(d[k],fc["D"][c][k])
        for i,row in terms.items():
            ref = old["forecast"] if R==40 and i=="G" else old["coeff"][i]
            if R==20:
                ref = ref["risks"]["2000"]
            for j,x in enumerate(ref["C"]):
                close(row["C"+str(j)],x)
            close(row["C2"],row["diag"]+row["off"])
            require(0<=row["count"]<=row["C2"],"C2 bounds")
            close(row["share"],row["count"]/row["C2"])
            x = row[c]
            if i=="G":
                for name in ("C0","C1","C2","diag","off","count"):
                    close(row[name],avg([terms[t][name] for t in pairs]))
                b2 = avg([terms[t][c]["beta"]**2 for t in pairs])
                require(row["eta"]==x["beta"]=="NA","G")
            else:
                if i in pairs:
                    a,b = i.split("-")
                    close(row["eta"],terms[a]["eta"]-terms[b]["eta"])
                beta = -row["eta"]*R/(R-1)/(m*r*(r-1))
                close(x["beta"],beta)
                close(row["count"],row["eta"]**2/(2*(R-1)))
                b2 = beta*beta
            close(b2,x["beta2"])
            close(row["count"],b2*d["W"]*500*(r-1))
            w = (row["C0"]+row["C1"]/r+row["C2"]/(r*(r-1)))/m
            close(w,ref["L"+str(r)])
            close(x["W"],w)
            close(x["L"],w-b2*(d["W"]-d["L"]))
            close(x["drop"],x["W"]-x["L"])
            close(x["fraction"],x["drop"]/w)
            close(x["zero"],0)
            for a in ("W","L"):
                close(row[a],row["A"][a]-row["B"][a])
            close(row["J"],row["A"]["drop"]-row["B"]["drop"])


def records():
    data = {}
    for row in rows("repeat"):
        key = (row["bank"],row["config"],row["arm"],row["scope"])
        v = data.setdefault(key,[])
        require(len(v)==int(row["b"]),key)
        v.append(tuple(float(row[k]) if row[k]!="NA" else None for k in
                       "score target z s D duplicate distinct repeated floor nonpos clip m r R c".split()))
    require(len(data)==96 and all(len(x)==N for x in data.values()),"coverage")
    return data


def subtract(x,y):
    return [i-j for i,j in zip(x,y,strict=True)]


def combine(x,y):
    return tuple(subtract(i,j) for i,j in zip(x,y,strict=True))


def moments(z,s=None):
    # 使用总和与平方和重建每个 n-1 样本的原始二阶矩及均值。
    n = len(z[0])
    total = [math.fsum(x) for x in z]
    bins = list(zip(*z))
    squares = [avg([v*v for v in row]) for row in bins]
    centered = [avg([(v-t/n)**2 for v,t in zip(row,total)]) for row in bins]
    sq = math.fsum(squares)
    deleted = [(sq-x)/(n-1)-avg([((t-v)/(n-1))**2 for t,v in zip(total,row)])
               for x,row in zip(squares,bins)]
    if s:
        alpha = 19/1999
        squares = [x+alpha*(avg(row)-x) for x,row in zip(squares,zip(*s))]
        sq = math.fsum(squares)
    return dict(mse=(squares,[(sq-x)/(n-1) for x in squares]),variance=(centered,deleted))


def interval(stat,row,loss=False,full=True):
    values,jack = stat
    n = len(values)
    x = avg(values)
    se = math.sqrt((n-1)*variance(jack))
    lo,hi = x-3*se,x+3*se
    require(int(row["n"])==n and row["sign"]==("negative" if hi<0 else "positive" if lo>0 else "uncertain"),row)
    for key,val in dict(mean=x,se=se,lower=lo,upper=hi).items():
        close(val,row[key],loss)
    if full:
        for k,f in (("min",min),("max",max)):
            close(row[k+"imum"],f(values),loss)
            require(int(row[k+"_b"])==values.index(f(values)),(k,row))
        require([sum(v<0 for v in values),sum(v>0 for v in values),values.count(0)]==
                [int(row[k]) for k in ("negative","positive","ties")],row)
    return lo,hi


def classify(w,l):
    if w[0]>0 and l[1]<0:
        return "retain"
    if w[1]<0 or l[0]>0:
        return "stop"
    return "insufficient"


def gate(z,forecast,lookup,full=False):
    out = {}
    for a in ("W","L"):
        out[a] = combine(*(moments([z[c,a]])["variance"] for c in "AB"))
    out["J"] = combine(out["W"],out["L"])
    out["loss"] = tuple([forecast**2-2*forecast*x for x in v] for v in out["J"])
    result = {k:interval(v,lookup(k),k=="loss",full) for k,v in out.items()}
    return classify(result["W"],result["L"])

def verify():
    checks = read("checks")
    lock = checks["frozen"]
    for name,h in checks["files"].items():
        require(digest(F/name)==h,name)
    require(seal(lock)==checks["lock_sha256"]==read("forecast")["lock"],"lock")
    pin = checks["score_seal"]["pin"]
    require(pin["forecast"]==checks["files"]["forecast.json"] and pin["lock"]==seal(lock)
            and not checks["score_seal"]["failed"] and checks["score_sha256"]==seal(checks["score_seal"]),"pin")
    for k,h in lock["scripts"].items():
        require(digest(ROOT/"tools"/k)==h,k)
    for k,h in lock["history"].items():
        require(digest(ROOT/k)==h,k)
    task = ROOT/"reports/031/TASK.md"
    require(digest(task if task.exists() else ROOT/"CODEX_NEXT.md")==lock["task"],"task")
    data = records()
    def index(name,fields,count):
        items = list(rows(name))
        d = {tuple(r[k] for k in fields.split()):r for r in items}
        require(len(d)==len(items)==count,name)
        return d
    summaries = index("summary","bank scope k config arm",144)
    contrasts = index("comparison","bank scope k held contrast metric",324)
    omit = index("leave_one","bank omit stat",512)
    decisions = {}
    for bank,R,attrs in [("cifar10",40,["S","E","P"]),("qnli",20,["E","Tn","P"])]:
        pairs = [i+"-"+j for i,j in itertools.combinations(attrs,2)]
        fc = read("forecast")["banks"][bank]
        require(seal(checks["inputs"][bank])==pin["inputs"][bank]==fc["inputs"],"receipt")
        prediction(bank,fc,R,attrs,pairs)
        groups = list(itertools.product("AB",ARMS))
        pz = {}
        for c,a in groups:
            m,r = (250,2) if c=="A" else (100,5)
            raw = {i:data[bank,c,a,i] for i in attrs+pairs}
            pz[c,a] = [x[2] for x in raw["P"]]
            for i,values in raw.items():
                if i in pairs:
                    f,g = i.split("-")
                for b,x in enumerate(values):
                    require(x[4:10]==raw["P"][b][4:10] and x[11:14]==(m,r,R)
                            and x[14]==1/r-(1/R if a=="N" else 0) and 0<=x[7]<=x[5]<=x[4]<=m*math.comb(r,2)
                            and 0<x[6]<=m and 0<=x[9]<=x[8]<=2000 and x[3]>=x[2]**2-1e-14,(i,b))
                    if a in ("N","N0"):
                        require(x[4]==0 and x[4:8]==data[bank,c,"N",i][b][4:8],"N")
                    if r==2:
                        require(x[4]==x[5]==x[7],"A")
                    close(x[0]-x[1],x[2])
                    if i in pairs:
                        for j in range(3):
                            close(x[j],raw[f][b][j]-raw[g][b][j])
                        require(x[10] is None,"pair clip")
                    else:
                        close(x[1],fc["truth"][i])
                        require(0<=x[10]<=2000,"clip")
        for i in attrs+pairs+["G"]:
            pred = fc["coeff"][i]
            for k in (["2000","100"] if i in ("P","G") else ["2000"]):
                full = k=="2000"
                stats = {}
                for c,a in groups:
                    v = [data[bank,c,a,j] for j in (pairs if i=="G" else [i])]
                    z = [[x[2] for x in col] for col in v]
                    s = [[x[3] for x in col] for col in v]
                    d = [x[4] for x in v[0]]
                    est = stats[c,a] = moments(z,None if full else s)
                    summary = summaries[bank,i,k,c,a]
                    bias2 = avg([avg(t)**2 for t in z])
                    mse = avg(est["mse"][0])
                    slope = beta = "NA"
                    if full and i!="G" and a=="W":
                        mu = avg(d)
                        slope = math.fsum((x-mu)*y for x,y in zip(d,z[0]))/len(d)/variance(d)
                        beta = pred[c]["beta"]
                    for key,value in dict(n=N,mse=mse,rmse=math.sqrt(mse),mean_D=avg(d),var_D=variance(d),
                            bias=avg(z[0]) if full and i!="G" else "NA",bias2=bias2 if full else "NA",
                            variance=mse-bias2 if full else "NA",slope=slope,beta=beta,
                            predicted=pred[c][a] if full and a in ("W","L") else "NA").items():
                        close(summary[key],value)
                for fixed,t in [(a,"A-B") for a in ARMS]+list(itertools.product("AB",["W-L","N-W","N0-N"])):
                    u,v = t.split("-")
                    left,right = ((u,fixed),(v,fixed)) if t=="A-B" else ((fixed,u),(fixed,v))
                    for name in (["mse","variance"] if full else ["mse"]):
                        row = contrasts[bank,i,k,fixed,t,name]
                        interval(combine(stats[left][name],stats[right][name]),row)
                        known = "NA"
                        if name=="variance" and fixed in ("W","L"):
                            known = pred[fixed]
                        if name=="variance" and t=="W-L":
                            known = pred[fixed]["drop"]
                        close(row["predicted"],known)
        result = checks["results"][bank]
        p = fc["coeff"]["P"]["J"]
        dec = gate(pz,p,result["gate"].__getitem__,True)
        for name in ("loss","J"):
            row = contrasts[bank,"P","2000","P",name,"loss" if name=="loss" else "variance"]
            close(row["predicted"],p if name=="J" else "NA")
            for key,x in result["gate"][name].items():
                require(row[key]==str(x),key)
        changes = 0
        for j in range(64):
            def item(name):
                return omit[bank,str(j),name]
            sub = {key:v[:j*32]+v[(j+1)*32:] for key,v in pz.items()}
            label = gate(sub,p,item)
            require(all(item(name)["verdict"]==label for name in ("W","L","J","loss")),"omit")
            changes += label!=dec
        require(changes==result["changes"] and dec==result["verdict"] and
                result["primary"]==(bank=="cifar10"),"decision")
        decisions[bank] = (dec,changes)
    print(dict(tests=tests,max_abs=errors,decisions=decisions))


if __name__=="__main__":
    verify()
