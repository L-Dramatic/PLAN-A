"""033 仅依赖标准库。核验公开表及判据，不访问本地实验缓存。"""
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
F = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"reports/033"
N = 2048
UNITS = ("2","3","4","5")
PATH = ("UH","UG","Ut","Ft")
tests = 0
errors = dict(ordinary=0.,percent=0.)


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
    errors[category] = max(errors[category],error)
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


def subtract(x,y):
    return [a-b for a,b in zip(x,y,strict=True)]


def label(x):
    return "A" if x<0 else "B" if x>0 else "tie"


def interval(row,v):
    n = len(v)
    mean = avg(v)
    se = math.sqrt(math.fsum((x-mean)**2 for x in v)/(n*(n-1)))
    lo,hi = mean-3*se,mean+3*se
    result = "B" if lo>0 else "A" if hi<0 else "insufficient"
    for k,x in dict(n=n,delta=mean,mcse=se,lower=lo,upper=hi).items():
        close(row[k],x)
    require(row["verdict"]==result and row["direction"]==label(mean),row)
    if "negative" in row:
        require([sum(x<0 for x in v),sum(x>0 for x in v),v.count(0)]==
                [int(row[k]) for k in ("negative","positive","ties")],row)
        for f,k,key in [(min,"minimum","min_b"),(max,"maximum","max_b")]:
            close(row[k],f(v))
            require(v.index(f(v))==int(row[key]),row)
    return result


def loss(x,protocol,c,k):
    prefix = protocol+"_"+c
    z,s = float(x[prefix+"_z"]),float(x[prefix+"_s"])
    # 通过异查询平均乘积复算，独立于生产的 alpha 实现。
    return (s+(k-1)*(2000*z*z-s)/1999)/k


def records(bank,repeat,M,R):
    data = {}
    constants = {}
    for b in range(N):
        common = None
        for u in UNITS:
            row = data[b,u] = repeat[bank,str(b),u]
            require([int(row[k]) for k in ("A_reads","B_reads","AB","union","H_reads","AH","BH")]
                    ==[500,500,200,800,M*(R-5),0,0],"design")
            stats = []
            for k in ("UA","FA","UB","FB","H","G"):
                x = float(row[k])
                floor,neg,clip = [int(row[k+"_"+j]) for j in ("floor","nonpos","clip")]
                require(abs(x)<=1 and 0<=neg<=floor<=2000 and 0<=clip<=2000,"counts")
                stats += [floor,neg]
            if common is not None:
                require(stats==common,"units")
            common = stats
            pair = row["tau"],row["G"]
            require(constants.setdefault(u,pair)==pair,"constant references")
            for p in PATH:
                for c in "AB":
                    a = float(row[p[0]+c])
                    y = float(row[p[1] if p[1]!="t" else "tau"])
                    z,s = float(row[p+"_"+c+"_z"]),float(row[p+"_"+c+"_s"])
                    close(a-y,z)
                    require(z*z-1e-15<=s<=4,"risk")
            for p,q,field in (("UH","UG","HG_ip"),("UG","Ut","Gt_ip")):
                shift = sum(sign*(loss(row,q,c,500)-loss(row,p,c,500)) for c,sign in zip("AB",[1,-1]))
                close(shift,-2*float(row[field]))
    return data


def verify():
    obj = json.loads((F/"checks.json").read_bytes())
    lock = obj["frozen"]
    for k,h in obj["files"].items():
        require(digest(F/k)==h,k)
    require(seal(lock)==obj["lock_sha256"] and seal(obj["tests"])==lock["tests"],"lock")
    require(lock["appendix"]==digest(F/"history.txt"),"history")
    for name in ("candidate","reference"):
        require(seal(obj[name])==obj[name+"_sha256"] and obj[name]["lock"]==seal(lock),name)
    for k,h in {**lock["scripts"],**lock["dependencies"]}.items():
        require(digest(ROOT/"tools"/k)==h,k)
    for k,h in lock["history"].items():
        require(digest(ROOT/k)==h,k)
    task = ROOT/"reports/033/TASK.md"
    require(digest(task if task.exists() else ROOT/"CODEX_NEXT.md")==lock["task"],"task")
    banks = list(obj["results"])
    size = len(banks)
    require(size>0,"no complete bank")
    rep = index("repeat","bank b unit",size*8192)
    main = index("summary","bank unit protocol k",size*30)
    comp = index("comparison","bank unit contrast",size*30)
    leave = index("leave_one","bank axis omit",size*68)
    answers = {}
    for bank in banks:
        R,M = {"cifar10":(40,300),"qnli":(20,400)}[bank]
        audit = obj["audits"][bank]
        ca,ref = [obj[t]["done"][bank] for t in ("candidate","reference")]
        require(len(ca["blocks"])==len(ref["blocks"])==64 and
                ca["binding"]["inputs"]==seal(audit["inputs"]) and
                ref["binding"]["candidate"]==obj["candidate_sha256"] and
                ref["binding"]["global_sha"]==seal(audit["global_info"]),"stages")
        require(max(audit["endpoint"]+[audit["global_info"]["old_tau"]]+
                    sum(audit["global_info"]["audit"],[]))<=1e-11,"audit")
        data = records(bank,rep,M,R)
        by_unit = {}
        for unit in (*UNITS,"all"):
            members = UNITS if unit=="all" else [unit]
            def vector(fn):
                return [avg([fn(data[b,u]) for u in members]) for b in range(N)]
            diff = {}
            for p in PATH:
                for k in ([100,500,2000] if p=="UH" else [500]):
                    x,y = [vector(lambda r:loss(r,p,c,k)) for c in "AB"]
                    row = main[bank,unit,p,str(k)]
                    for c,v in zip("AB",[x,y]):
                        close(row["mse_"+c],avg(v))
                        close(row["rmse_"+c],math.sqrt(avg(v)))
                    close(row["reduction"],100*(1-math.sqrt(avg(x)/avg(y))) if avg(y) else "NA","percent")
                    delta = subtract(x,y)
                    interval(row,delta)
                    if k==500:
                        diff[p] = delta
            by_unit[unit] = diff["UH"]
            for p,q in zip(PATH,PATH[1:]):
                interval(comp[bank,unit,q+"-"+p],subtract(diff[q],diff[p]))
            off = avg(vector(lambda r:float(r["d_off"])))
            gap = avg(diff["UH"])-off
            center = -2*math.fsum(vector(lambda r:float(r["center_ip"])))/(N-1)
            close(gap,center)
            for key,x in (("off",off),("UH-off",gap),("center_check",center)):
                row = comp[bank,unit,key]
                close(row["delta"],x)
                require(row["direction"]==label(x) and all(row[k]=="NA" for k in
                        "n mcse lower upper verdict negative positive ties minimum min_b maximum max_b".split()),key)
        result = obj["results"][bank]
        base = by_unit["all"]
        answer = interval(result["gate"],base)
        require(result["primary"]==(bank=="cifar10"),"scope")
        for k,x in dict(off=off,gap=gap,center_check=center).items():
            close(result[k],x)
        changed = False
        for axis,ids in [("block",map(str,range(64))),("unit",UNITS)]:
            subsets = []
            for j in ids:
                if axis=="block":
                    values = [x for b,x in enumerate(base) if b//32!=int(j)]
                else:
                    values = [avg([by_unit[u][b] for u in UNITS if u!=j]) for b in range(N)]
                row = leave[bank,axis,j]
                interval(row,values)
                subsets.append(row)
            detail = result["sensitivity"][axis]
            flips = sum(r["direction"]!=label(avg(base)) for r in subsets)
            changes = sum(r["verdict"]!=answer for r in subsets)
            changed |= changes>0
            require(flips==detail["sign_changes"] and changes==detail["decision_changes"],axis)
            for key,ends in detail["ranges"].items():
                for f,x in zip((min,max),ends):
                    close(x,f(float(r[key]) for r in subsets))
        pause = changed or min(avg(base)*off,avg(base)*avg(diff["UG"]))<=0
        require(pause==result["pause"],"scope restriction")
        answers[bank] = dict(decision=answer,pause=pause)
    print(dict(tests=tests,max_abs=errors,results=answers,failed=obj["failed"]))


if __name__=="__main__":
    verify()
