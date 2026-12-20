"""只用标准库，从公开逐重复统计独立复算。无写入，无数据集依赖。"""
import csv
import hashlib
from itertools import combinations
import json
from math import fsum,sqrt,isfinite
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
H = ("T","T_F","T_beta","T_L","T_JK","T_J")


def require(flag,msg):
    if not flag:
        raise ValueError(msg)


def avg(v):
    return fsum(v)/len(v)


def rms(v):
    return sqrt(avg(v))


def status(labels):
    if "stop" in labels:
        return "stop"
    return "insufficient" if "insufficient" in labels else "retain"


def rebuild(folder,rec,budget):
    n,q,m,c = [budget[key] for key in ("B","Q","m","chunk")]
    ids = [i for i in "SEP" if i in rec["target"]]
    scopes = ids+["G"] if len(ids)==3 else ids
    audit = dict(tests=0,max_abs=0.,max_pct=0.)

    def table(name,size,*keys):
        with (folder/(name+".csv")).open(encoding="utf8",newline="") as f:
            rows = list(csv.DictReader(f))
        d = {tuple(r[a] for a in keys):r for r in rows}
        require(len(d)==len(rows)==size,name)
        return d

    def test(row,**values):
        for k,v in values.items():
            audit["tests"] += 1
            if isinstance(v,float):
                err = abs(float(row[k])-v)
                key = "max_pct" if k=="pct" else "max_abs"
                require(isfinite(err) and err<(2e-10 if k=="pct" else 2e-12),(k,row[k],v))
                audit[key] = max(audit[key],err)
            else:
                require(str(row[k])==str(v),(k,row[k],v))

    rep = table("repeat",len(ids)*6*n,"attr","method","b")
    summary = table("summary",len(ids)*6,"attr","method")
    comp = table("comparison",len(scopes)*5,"scope","control")
    pairs = list(combinations(ids,2))
    gap = table("gaps",len(pairs)*6,"pair","method")
    omit = table("leave_one",len(scopes)*5*n//c,"omit","scope","control")
    z,L,tau,common,total = {},{},{},{},{}
    for i in ids:
        tau[i] = rec["target"][i]["mean"]
        for h in H:
            rows = [rep[i,h,str(b)] for b in range(n)]
            def col(key):
                return [float(r[key]) for r in rows]
            z[i,h] = col("z")
            L[i,h] = [x*x for x in z[i,h]]
            for b,r in enumerate(rows):
                test(r,q=q,target=tau[i],z=float(r["score"])-tau[i])
                require(float(r["single_mse"])+1e-14>=L[i,h][b],"Jensen")
                base = rep[i,"T",str(b)]
                test(r,**{a:base[a] for a in ("floor","nonpos","base_clip")})
                require(0<=int(r["nonpos"])<=int(r["floor"])<=q and 0<=int(r["clip"])<=q,"events")
                if h=="T_JK":
                    test(r,drop_n=q*m,raw_z=float(r["raw_mean"])-tau[i])
                    require(0<=int(r["drop_nonpos"])<=int(r["drop_floor"])<=q*m
                            and 0<=int(r["drop_clip"])<=q*m and
                            0<=float(r["excess_max"])<=float(r["excess_sum"]),"delete counts")
            s = summary[i,h]
            test(s,n=n,nq=n*q,target=tau[i],score=avg(col("score")),bias=avg(z[i,h]),
                 mse=avg(L[i,h]),rmse=rms(L[i,h]),single_mse=avg(col("single_mse")))
            for a in ("clip","base_clip","floor","nonpos","drop_n","drop_floor","drop_clip","drop_nonpos"):
                test(s,**{a:sum(int(r[a]) for r in rows) if h=="T_JK" or not a.startswith("drop") else "NA"})
            if h=="T_JK":
                test(s,raw_bias=avg(col("raw_z")),raw_rmse=rms([x*x for x in col("raw_z")]),
                     excess_sum=fsum(col("excess_sum")),excess_max=max(col("excess_max")))
    identity = 0.
    for h in H:
        errors = []
        for i,j in pairs:
            d = tau[i]-tau[j]
            err = [a-b for a,b in zip(z[i,h],z[j,h])]
            errors.append(err)
            pred = [x+d for x in err]
            test(gap[i+"-"+j,h],target=d,n=n,gap=avg(pred),bias=avg(err),
                 mae=avg(list(map(abs,err))),rmse=rms([x*x for x in err]),
                 reverse=sum(t*d<0 for t in pred),ties=pred.count(0.),truth_ties=n if not d else 0)
        if len(ids)==3:
            L["G",h] = [fsum(t*t for t in a)/3 for a in zip(*errors)]
            common[h] = [avg(a)**2 for a in zip(*(z[i,h] for i in ids))]
            total[h] = [avg(a) for a in zip(*(L[i,h] for i in ids))]
            identity = max(identity,max(abs(t-u-v/3) for t,u,v in zip(total[h],common[h],L["G",h])))
    require(identity<1e-14,"identity")
    audit["identity"] = identity
    diffs = {(i,h):[x-y for x,y in zip(L[i,"T_J"],L[i,h])] for i in scopes for h in H[:-1]}
    changes = dict.fromkeys(scopes+["primary"],0)
    for block in range(-1,n//c):
        verdict = {}
        for i in scopes:
            labels = []
            best = min(H[:-1],key=lambda h:avg(L[i,h]))
            for h in H[:-1]:
                full = diffs[i,h]
                d = full if block<0 else full[:block*c]+full[(block+1)*c:]
                a,size = avg(d),len(d)
                se = sqrt(fsum((x-a)*(x-a) for x in d)/((size-1)*size))
                lo,hi = a-3*se,a+3*se
                label = "stop" if lo>0 else "retain" if hi<0 else "insufficient"
                labels.append(label)
                row = comp[i,h] if block<0 else omit[str(block),i,h]
                test(row,n=size,delta=a,se=se,lower=lo,upper=hi,gate=label)
                if block<0:
                    r,s = rms(L[i,h]),rms(L[i,"T_J"])
                    test(row,best=best,control_rmse=r,joint_rmse=s,rmse_drop=r-s,
                         pct=100*(r-s)/r if r else "NA",win=sum(x<0 for x in d),
                         loss=sum(x>0 for x in d),tie=d.count(0.),worst=max(d),worst_b=d.index(max(d)),
                         best_delta=min(d),best_b=d.index(min(d)))
                    if i=="G":
                        test(row,avg_delta=avg(total["T_J"])-avg(total[h]),
                             common_delta=avg(common["T_J"])-avg(common[h]),gap_third=a/3)
            verdict[i] = status(labels)
        verdict["primary"] = status([verdict["S"],verdict["E"]]) if {"S","E"}<=set(ids) else "incomplete"
        if block<0:
            require(verdict==rec["verdicts"],"verdicts")
        else:
            for i in scopes:
                for h in H[:-1]:
                    test(omit[str(block),i,h],primary=verdict["primary"],verdict=verdict[i])
            for i,t in verdict.items():
                changes[i] += int(rec["verdicts"][i]!=t)
    require(changes==rec["changes"],"changes")
    return dict(**audit,verdicts=rec["verdicts"],changes=changes)


def verify(folder):
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    def seal(x):
        return hashlib.sha256((json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()).hexdigest()
    data = json.loads((folder/"checks.json").read_bytes())
    lock = data["frozen"]
    require(seal(lock)==data["lock_sha256"]==data["inputs"]["lock"] and
            seal(data["tests"])==lock["tests_sha256"] and seal(data["result"])==data["decision_sha256"]
            and seal(data["inputs"])==data["result"]["sealed"]["inputs"],"binding")
    for files,path in ((data["csv_sha256"],folder),(lock["scripts"],ROOT/"tools"),(lock["history"],ROOT)):
        for name,h in files.items():
            require(digest(path/name)==h,name)
    task = ROOT/"reports/027/TASK.md"
    require(digest(task if task.exists() else ROOT/"CODEX_NEXT.md")==lock["task_sha256"],"task")
    result = rebuild(folder,data["result"],lock["budget"])
    require(result==data["public"],"public")
    return result


if __name__=="__main__":
    print(verify(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"reports/027"))
