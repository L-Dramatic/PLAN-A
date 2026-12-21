"""标准库只读复算。用试跑表、逐重复均分与真值独立重建。"""
import csv
import hashlib
from itertools import combinations
import json
from math import fsum,sqrt,isfinite
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def require(flag,msg):
    if not flag:
        raise ValueError(msg)


def avg(v):
    return fsum(v)/len(v)


def sq(v):
    return [x*x for x in v]


def sub(x,y):
    return [a-b for a,b in zip(x,y,strict=True)]


def rms(v):
    return sqrt(avg(v))


def rebuild(folder,rec,budget):
    n,q,c = [budget[key] for key in ("B","Q","chunk")]
    ids = "SEP"
    scopes = ["S","E","P","S-E","S-P","E-P","G","ind"]
    configs = ("A","Ap","B")
    audit = dict(tests=0,max_abs=0.,max_pct=0.)

    def table(name,size,*cols):
        if size==0:
            return {}
        with (folder/(name+".csv")).open(encoding="utf8",newline="") as f:
            rows = list(csv.DictReader(f))
        data = {tuple(r[k] for k in cols):r for r in rows}
        require(len(data)==len(rows)==size,name)
        return data

    def test(row,kind="max_abs",**values):
        for k,v in values.items():
            audit["tests"] += 1
            if isinstance(v,float):
                err = abs(float(row[k])-v)
                key = "max_pct" if k=="pct" else kind
                tol = {"max_abs":1e-12,"max_pct":1e-10}[key]
                require(isfinite(err) and err<=tol+abs(v)*1e-12,(k,row[k],v))
                audit[key] = max(audit[key],err)
            else:
                require(str(row[k])==str(v),(k,row[k],v))

    pilot = table("pilot",8*n,"scope","b")
    choices = {k:[] for k in scopes}
    for b in range(n):
        moment = {}
        for i in scopes:
            r = pilot[i,str(b)]
            need = ids if i in ("G","ind") else i.split("-")
            reason = "+".join(k for k in ["zeroV",*("zero"+x for x in need)]
                              if any(int(r[k+"_"+str(j)]) for j in range(5)))
            test(r,fallback=int(bool(reason)),reason=reason or "none",pilot=100,extra=400)
            choice = "B"
            if not reason:
                a,d,e = moment[i] = [float(r["v"+str(j)]) for j in range(3)]
                if i in ("G","ind"):
                    group = scopes[3:6] if i=="G" else ids
                    for j in range(3):
                        test(r,**{"v"+str(j):avg([moment[k][j] for k in group])*(1 if i=="G" else 2)})
                u,v,w = a,4*d-4*a,2*e+2*a-4*d
                ap = (u+v/2+w/2)/225
                fixed = (u+v/5+w/20)/100
                test(r,C0=u,C1=v,C2=w,Ap=ap,B=fixed)
                for key in ("C0","C1","C2","Ap","B"):
                    test(r,**{"neg_"+key:int(float(r[key])<0)})
                choice = "Ap" if e/225<(.3*a+.6*d+.1*e)/100 else "B"
            else:
                test(r,Ap="NA",B="NA")
            test(r,choice=choice,scored=450 if choice=="Ap" else 500)
            choices[i].append(choice)
    rep = table("repeat",9*n,"config","attr","b")
    loss,single = {},{}
    for cfg in configs:
        z = {}
        m,r = budget["config"][cfg]
        for i in ids:
            tau = rec["target"]["truth"][i]["mean"]
            data = [rep[cfg,i,str(b)] for b in range(n)]
            for row in data:
                test(row,m=m,r=r,reads=m*r,q=q,target=tau,z=float(row["score"])-tau)
                require(float(row["single_mse"])+1e-14>=float(row["z"])**2 and
                        0<=int(row["nonpos"])<=int(row["floor"])<=q and
                        0<=int(row["clip"])<=q and 0<int(row["distinct"])<=m,"counts")
                ref = rep[cfg,"S",row["b"]]
                test(row,**{k:ref[k] for k in ("floor","nonpos","distinct","repeated","duplicate")})
            z[i] = [float(t["z"]) for t in data]
            loss[cfg,i] = sq(z[i])
            if i=="P":
                single[cfg] = [float(t["single_mse"]) for t in data]
        for key in scopes[3:6]:
            loss[cfg,key] = sq(sub(z[key[0]],z[key[-1]]))
        loss[cfg,"G"] = [avg([loss[cfg,k][b] for k in scopes[3:6]]) for b in range(n)]
        loss[cfg,"ind"] = loss[cfg,"G"]
    def selected(task,i,virtual=False):
        return [loss["A" if virtual and k=="Ap" else k,task][b] for b,k in enumerate(choices[i])]
    for i in "GP":
        loss["J",i] = selected(i,i)
        loss["H",i] = loss["A" if i=="G" else "B",i]
        loss["V",i] = selected(i,i,True)
    loss["ind","G"] = selected("G","ind")
    test(rec,disagree=sum(x!=y for x,y in zip(choices["G"],choices["ind"])))
    summary = table("summary",15,"rule","scope")
    for h in "ABHJV":
        loss[h,"R"] = [(x+y)/2 for x,y in zip(loss[h,"G"],loss[h,"P"])]
        for i in "GPR":
            x = loss[h,i]
            test(summary[h,i],n=n,mse=avg(x),rmse=rms(x))
    comp = table("comparison",33,"group","scope","left","right")
    def interval(row,x):
        size,a = len(x),avg(x)
        se = sqrt(fsum((v-a)**2 for v in x)/(size*(size-1)))
        lo,hi = a-3*se,a+3*se
        sign = "negative" if hi<0 else "positive" if lo>0 else "uncertain"
        test(row,n=size,mean=a,se=se,lower=lo,upper=hi,sign=sign)
        return sign
    for (group,i,l,r),row in comp.items():
        if group=="query":
            k = int(i)
            def query(cfg):
                return [a+(q-k)*(s-a)/((q-1)*k) for a,s in zip(loss[cfg,"P"],single[cfg])]
            left,right = query(l),query(r)
        else:
            left,right = loss[l,i],loss[r,i]
        x = sub(left,right)
        interval(row,x)
        ra,rb = rms(left),rms(right)
        test(row,win=sum(v<0 for v in x),loss=sum(v>0 for v in x),tie=x.count(0.),
             min_b=x.index(min(x)),max_b=x.index(max(x)),minimum=min(x),maximum=max(x),
             left_rmse=ra,right_rmse=rb,drop=rb-ra,pct=100*(rb-ra)/rb if rb else "NA")
    for h in "ABH":
        a,b = [avg(sub(loss["J",i],loss[h,i])) for i in "GP"]
        test(rec["lines"][h],G=a,P=b,slope=a-b,root=b/(b-a) if b!=a else "NA")
    for i in "GPR":
        for x,y,v in zip(loss["J",i],loss["H",i],loss["V",i]):
            require(abs(x-y-((x-v)+(v-y)))<1e-13,"cost")
    omit = table("leave_one",3*n//c,"omit","control")
    changes = 0
    for block in range(-1,n//c):
        signs = []
        for h in "ABH":
            d = sub(loss["J","R"],loss[h,"R"])
            x = d if block<0 else d[:block*c]+d[(block+1)*c:]
            row = comp["strategy","R","J",h] if block<0 else omit[str(block),h]
            signs.append(interval(row,x))
        verdict = ("retain" if signs.count("negative")==3 else
                   "stop" if "positive" in signs else "insufficient")
        if block<0:
            test(rec,verdict=verdict)
        else:
            changes += int(verdict!=rec["verdict"])
            for h in "ABH":
                test(omit[str(block),h],verdict=verdict)
    test(rec,changes=changes)
    return dict(**audit,verdict=rec["verdict"],changes=changes)


def verify(folder):
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    def seal(x):
        return hashlib.sha256((json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()).hexdigest()
    data = json.loads((folder/"checks.json").read_bytes())
    lock = data["frozen"]
    require(seal(lock)==data["lock_sha256"]==data["inputs"]["lock"] and
            seal(data["tests"])==lock["tests_sha256"] and seal(data["result"])==data["decision_sha256"]
            and seal(data["inputs"])==data["sealed"]["binding"]["inputs"],"binding")
    require(seal(data["choices"])==data["sealed"]["binding"]["choices"] and
            seal(data["sealed"])==data["result"]["target"]["upstream"] and
            data["inputs"]["member"]==lock["unit"]==1,"chain")
    for files,path in ((data["csv_sha256"],folder),(lock["scripts"],ROOT/"tools"),(lock["history"],ROOT)):
        for name,h in files.items():
            require(digest(path/name)==h,name)
    task = ROOT/"reports/029/TASK.md"
    require(digest(task if task.exists() else ROOT/"CODEX_NEXT.md")==lock["task_sha256"],"task")
    result = rebuild(folder,data["result"],lock["budget"])
    require(result==data["public"],"public")
    return result


if __name__=="__main__":
    print(verify(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"reports/029"))
