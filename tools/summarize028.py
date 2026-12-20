"""标准库只读复算。用公开系数、逐重复均分与真值独立重建。"""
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
    fc = json.loads((folder/"forecast.json").read_bytes())
    ids = [i for i in "SEP" if i in fc["truth"]]
    configs = list(rec["audits"])
    pairs = list(combinations(ids,2))
    keys = [i+"-"+j for i,j in pairs]
    audit = dict(tests=0,max_abs=0.,max_pct=0.,max_gate=0.)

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
                tol = {"max_abs":1e-12,"max_gate":1e-22,"max_pct":1e-10}[key]
                require(isfinite(err) and err<=tol+abs(v)*1e-12,(k,row[k],v))
                audit[key] = max(audit[key],err)
            else:
                require(str(row[k])==str(v),(k,row[k],v))

    scopes = ids+keys
    risk = {}
    for i in scopes:
        a,b,d = fc["coeff"][i]["C"]
        risk[i] = {r:(a+b/r+d/(r*(r-1)))/(500/r) for r in (2,5)}
        test(fc["coeff"][i],L2=risk[i][2],L5=risk[i][5])
        require(max(fc["coeff"][i]["residual"])<1e-10,"residual")
    if len(ids)==3:
        scopes.append("G")
        risk["G"] = {r:avg([risk[i][r] for i in keys]) for r in (2,5)}
        p = risk["G"][2]-risk["G"][5]
        h = dict(h0=0.,h1=2*avg([risk[i][2]-risk[i][5] for i in ids]),h2=-.6*2.5226670588675015e-5)
        test(fc["forecast"],p=p,**h,L2=risk["G"][2],L5=risk["G"][5],
             direction="A" if p<0 else "B" if p>0 else "tie")
        for j,x in enumerate(fc["forecast"]["C"]):
            test({"C":x},C=avg([fc["coeff"][i]["C"][j] for i in keys]))
    for v in fc["boundary"].values():
        test(v,q=q,above=sum(v["bins"][4:]),equal=v["bins"][3],fraction=v["above"]/q)
        require(sum(v["bins"])==q,"bins")
        for i,j in pairs:
            test(v["drift"],**{i+"-"+j:v["drift"][i]-v["drift"][j]})
    rep = table("repeat",len(ids)*len(configs)*n,"config","attr","b")
    summary = table("summary",len(scopes)*len(configs),"config","scope")
    z,loss = {},{}
    for cfg in configs:
        m,r = budget["config"][cfg]
        for i in ids:
            y = fc["truth"][i]["mean"]
            v = z[cfg,i] = []
            for b in range(n):
                t = rep[cfg,i,str(b)]
                a = float(t["score"])-y
                test(t,m=m,r=r,q=q,reads=m*r,target=y,z=a)
                v.append(a)
                require(abs(float(t["score"]))<=1 and float(t["single_mse"])+1e-14>=a*a and
                        0<=int(t["nonpos"])<=int(t["floor"])<=q and 0<=int(t["clip"])<=q and
                        0<int(t["distinct"])<=m and 0<=int(t["repeated"])<=min(m,int(t["duplicate"]))
                        and int(t["duplicate"])<=m*(r-1),"counts")
                base = rep[cfg,ids[0],str(b)]
                test(t,**{k:base[k] for k in ("floor","nonpos","distinct","duplicate","repeated")})
        for i,j in pairs:
            z[cfg,i+"-"+j] = sub(z[cfg,i],z[cfg,j])
        for i in scopes:
            vecs = [z[cfg,i]] if i!="G" else [z[cfg,k] for k in keys]
            values = loss[cfg,i] = [avg(sq(x)) for x in zip(*vecs)]
            bias2 = avg([avg(x)**2 for x in vecs])
            mse = avg(values)
            L = risk[i][r]
            test(summary[cfg,i],n=n,bias=avg(vecs[0]) if i!="G" else "NA",bias2=bias2,variance=mse-bias2,
                 mse=mse,rmse=sqrt(mse),L=L,var_minus_L=mse-bias2-L,mse_minus_L=mse-L)
    if {"B","Bp"}<=set(configs):
        pair = table("pairing",len(scopes)-len(ids),"scope")
        def cross(x,y):
            return avg(sq(x))+avg(sq(y))-2*(fsum(x)*fsum(y)-fsum(a*b for a,b in zip(x,y)))/(n*(n-1))
        vals = {}
        for i,j in pairs:
            x,y,u,v = z["B",i],z["B",j],z["Bp",i],z["Bp",j]
            vals[i+"-"+j] = [avg(sq(sub(x,y))+sq(sub(u,v))),avg(sq(sub(x,v))+sq(sub(u,y))),
                             (cross(x,y)+cross(u,v))/2]
        if len(ids)==3:
            vals["G"] = [avg(a) for a in zip(*vals.values())]
        for k,(a,b,d) in vals.items():
            test(pair[k,],n=n,same=a,swap=b,cross=d,same_rmse=sqrt(a),swap_rmse=sqrt(b),
                 cross_rmse=sqrt(d),copies=a-b,subsets=b-d)
    if len(ids)!=3 or not {"A","B"}<=set(configs):
        require(rec["verdict"]=="incomplete","missing")
        return audit
    series = {i:sub(loss["A",i],loss["B",i]) for i in scopes}
    delta = series["G"]
    for key,w in h.items():
        series[key] = [(p-x)**2-(w-x)**2 for x in delta]
    series["direction"] = [x if p<0 else -x if p>0 else 0. for x in delta]
    test(rec["errors"],**{k:v-avg(delta) for k,v in dict(h,p=p).items()})
    main = ("h0","h1","direction","h2","G")
    comp = table("comparison",len(series),"scope")
    omit = table("leave_one",5*n//c,"omit","scope")
    changes = config_changes = 0
    for block in range(-1,n//c):
        signs = {}
        for i in (series if block<0 else main):
            full = series[i]
            x = full if block<0 else full[:block*c]+full[(block+1)*c:]
            row = comp[i,] if block<0 else omit[str(block),i]
            size,a = len(x),avg(x)
            se = sqrt(fsum((v-a)**2 for v in x)/(size*(size-1)))
            lo,hi = a-3*se,a+3*se
            sign = signs[i] = "positive" if lo>0 else "negative" if hi<0 else "uncertain"
            mode = "max_gate" if i in h else "max_abs"
            test(row,mode,n=size,mean=a,se=se,lower=lo,upper=hi,sign=sign)
            if block<0:
                test(row,mode,neg=sum(v<0 for v in x),pos=sum(v>0 for v in x),tie=x.count(0.),
                     min_b=x.index(min(x)),max_b=x.index(max(x)),minimum=min(x),maximum=max(x))
                if i in scopes:
                    ra,rb = rms(loss["A",i]),rms(loss["B",i])
                    test(row,rmse_A=ra,rmse_B=rb,drop=rb-ra,pct=100*(rb-ra)/rb if rb else "NA")
        votes = [signs[k] for k in main[:3]]
        verdict = ("retain" if votes.count("negative")==3 else
                   "stop" if "positive" in votes else "insufficient")
        better = {"negative":"A","positive":"B","uncertain":"uncertain"}[signs["G"]]
        if block<0:
            test(rec,verdict=verdict,better=better)
        else:
            changes += int(verdict!=rec["verdict"])
            config_changes += int(better!=rec["better"])
            for key in main:
                test(omit[str(block),key],verdict=verdict,better=better)
    test(rec,changes=changes,config_changes=config_changes)
    return dict(**audit,verdict=rec["verdict"],better=rec["better"],changes=changes,config_changes=config_changes)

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
    require(data["forecast_sha256"]==digest(folder/"forecast.json")==data["sealed"]["binding"]["sha256"],
            "forecast")
    for files,path in ((data["csv_sha256"],folder),(lock["scripts"],ROOT/"tools"),(lock["history"],ROOT)):
        for name,h in files.items():
            require(digest(path/name)==h,name)
    task = ROOT/"reports/028/TASK.md"
    require(digest(task if task.exists() else ROOT/"CODEX_NEXT.md")==lock["task_sha256"],"task")
    result = rebuild(folder,data["result"],lock["budget"])
    require(result==data["public"],"public")
    return result


if __name__=="__main__":
    print(verify(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"reports/028"))
