"""仅凭 025 公开表与标准库复算。"""
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics as st

ROOT = Path(__file__).resolve().parents[1]/"reports"/"025"


def check(ok,label):
    if not ok:
        raise ValueError(label)


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


def digest(x):
    return sha((json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+"\n").encode())


def index(folder,name,keys):
    data = {}
    with (folder/(name+".csv")).open(encoding="utf8",newline="") as f:
        for row in csv.DictReader(f):
            key = tuple(row[k] if k in ("method","left","right") else int(row[k]) for k in keys.split())
            check(key not in data,"duplicate "+name)
            data[key] = row
    return data


def decide(flags):
    check(len(flags)==4,"main count")
    return "stop" if "stop" in flags else "unresolved" if "unresolved" in flags else "retain"


def rebuild(folder,lock):
    names = dict(predictions="i j m r",blocks="i j m r b",summary="i j m r",leave_one="i j m r omit_b",
                 differences="i j m",comparison="i j m r Q left right",methods="i j m r Q method")
    tables = {k:index(folder,k,v) for k,v in names.items()}
    sizes = dict(predictions=36,blocks=2304,summary=36,leave_one=2304,differences=18,comparison=180,methods=216)
    check({k:len(v) for k,v in tables.items()}==sizes,"counts")
    errors = []
    def match(row,**want):
        for k,y in want.items():
            x = row[k]
            if y is None:
                check(x=="" or x is None,k)
            elif isinstance(y,str):
                check(x==y,k)
            else:
                err = abs(float(x)-y)
                check(err<=1e-11,f"{k}: {x} vs {y}")
                errors.append(err)
    def values(key,field):
        return [float(tables["blocks"][(*key,b)][field]) for b in range(64)]
    def mean(v):
        return math.fsum(v)/len(v)
    def se(v):
        return st.stdev(v)/math.sqrt(len(v))
    checks = []
    verdicts = [[] for _ in range(65)]
    for idx,key in enumerate(itertools.product(range(2),range(3),(100,200,400),(5,20))):
        i,j,m,r = key
        tau = (.45,.25)[i]
        lam = (0.,.18777943860856183,3.4301459729446515)[j]
        a = (tau**3-tau)/(2*(m-1))
        def noise(r):
            t = lam/r
            return tau*t/4*((2+3*t)/(m-1)+3*t/(m*(r-1)))
        d = noise(r)
        p = a+d
        main = i==0 and j!=0 and m!=200 and r==5
        theory = dict(tau=tau,lam=lam,a=a,d=d,p=p,d_diff=noise(5)-noise(20),main=int(main))
        match(lock["predictions"][idx],**theory,i=i,j=j,m=m,r=r)
        match(tables["predictions"][key],**theory)
        row = tables["summary"][key]
        match(row,**theory)
        def col(k):
            return values(key,k)
        for b in range(64):
            part = tables["blocks"][(*key,b)]
            check(int(part["n"])==64000 and all(math.isfinite(float(x)) for x in part.values() if x),"block")
            check(all(0<=int(part[k])<=64000 for k in ("floor","nonpositive","T_clip")),"counts")
            match(part,e=float(part["T_bias"])-float(part["lcv"]),naive=float(part["T_bias"]))
            if r==20:
                check(all(not part[k] for k in part if k.startswith(("T_beta","T_J","T_F","T_L"))),"20")
            elif j==0:
                for ext in ("_bias","_mse1","_mse2000"):
                    check(part["T_beta"+ext]==part["T"+ext] and part["T_J"+ext]==part["T_F"+ext],"zero")
        raw,cv = col("T_bias"),col("lcv")
        e = [x-y for x,y in zip(raw,cv)]
        match(row,naive=mean(raw),naive_se=se(raw),lcv=mean(cv),lcv_se=se(cv),
              lcv_z=mean(cv)/se(cv) if se(cv) else None,n=4096000,blocks=64,
              floor=sum(col("floor")),nonpositive=sum(col("nonpositive")),clip=sum(col("T_clip")))
        for b in range(65):
            subset = e[:b]+e[b+1:]
            u,s = mean(subset),se(subset)
            z = dict(bias=u,se=s,three_se=3*s)
            margins = []
            for name,forecast in (("zero",0.),("a",a),("d",d),("p",p)):
                z["error_"+name] = u-forecast
                z["abs_"+name] = abs(u-forecast)
                if name!="p":
                    margin = ((u-forecast)+(u-p))/2
                    margin = margin if p>forecast else -margin if p<forecast else 0.
                    margins.append(margin)
                    z["margin_"+name] = margin
            status = "diagnostic"
            if main:
                status = "stop" if min(margins)<-3*s else "retain" if min(margins)>3*s else "unresolved"
                verdicts[b].append(status)
            match(row if b==64 else tables["leave_one"][(*key,b)],**z,min_margin=min(margins),status=status)
        if r==5:
            diff = [u-v for u,v in zip(e,values((i,j,m,20),"e"))]
            target = noise(5)-noise(20)
            match(tables["differences"][i,j,m],observed=mean(diff),se=se(diff),predicted=target,
                  error=mean(diff)-target,absolute=abs(mean(diff)-target))
        for q in (1,2000):
            losses = {}
            for k in (("T",) if r==20 else ("T","T_beta","T_F","T_J","T_L")):
                arr = losses[k] = col(k+"_mse"+str(q))
                check(min(arr)>=0,"squared errors")
                biases = col(k+"_bias")
                u,v = mean(biases),mean(arr)
                check(v-u*u>=-1e-15,"negative variance")
                match(tables["methods"][(*key,q,k)],n=4096000//q,bias=u,abs_bias=abs(u),bias_se=se(biases),
                      sd=math.sqrt(max(0.,v-u*u)),mse=v,mse_se=se(arr),rmse=math.sqrt(v),
                      rmse_change_pct=100*(math.sqrt(v/mean(losses["T"]))-1),
                      floor=sum(col("floor")),clip=sum(col(k+"_clip")))
            if r==20:
                continue
            for left,right in (("T_J","T"),("T_J","T_beta"),("T_J","T_F"),("T_J","T_L"),("T_beta","T")):
                diffs = [x-y for x,y in zip(losses[left],losses[right])]
                delta,s = mean(diffs),se(diffs)
                passed = None
                if main and q==2000 and left=="T_J" and (right=="T" or (j==2 and right in ("T_beta","T_F"))):
                    passed = int(delta+(0 if right=="T" else 3*s)<0)
                    checks.append(passed)
                label = left+"_vs_"+right+"_"+str(q)
                better,worse = (sum(col(label+"_"+x)) for x in ("better","worse"))
                match(tables["comparison"][(*key,q,left,right)],diff=delta,se=s,three_se=3*s,
                      better=better,worse=worse,tied=4096000//q-better-worse,
                      blocks_lower=sum(x<0 for x in diffs),blocks_higher=sum(x>0 for x in diffs),passed=passed)
    check(len(checks)==8,"screen")
    leave = list(map(decide,verdicts[:64]))
    for key,row in tables["leave_one"].items():
        match(row,overall=leave[key[-1]])
    gate = dict(primary=decide(verdicts[-1]),screen="candidate" if all(checks) else "not_selected",
                passed=sum(checks),leave=leave)
    return dict(gate=gate,comparisons=len(errors),max_abs_diff=max(errors))


def verify(folder):
    c = json.loads((folder/"checks.json").read_bytes())
    check(digest(c["frozen"])==c["lock_sha256"] and digest(c["audit"])==c["frozen"]["acceptance_sha256"],"lock")
    check(set(c["csv_sha256"])=={p.name for p in folder.glob("*.csv")},"files")
    for k,h in c["csv_sha256"].items():
        check(sha((folder/k).read_bytes())==h,k)
    result = rebuild(folder,c["frozen"])
    check(digest(result["gate"])==c["decision_sha256"] and result["gate"]==c["public"]["gate"],"gate")
    return {k:v for k,v in result.items() if k!="gate"} | {k:v for k,v in result["gate"].items() if k!="leave"}


if __name__=="__main__":
    print(verify(ROOT))
