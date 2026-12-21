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
    ids = [i for i in ("E","Tn","P") if i in fc["truth"]]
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
    ks = (min(100,q-1),q)
    allkeys = scopes+(["G"] if len(ids)==3 else [])
    ep = fc["coeff"]
    pred = {}
    for i in allkeys:
        for k in ks:
            a = (q-k)/(k*(q-1))
            t = ep[i]["risks"][str(k)]
            coeff = []
            for j in range(3):
                if i=="G":
                    for side in ("one","full"):
                        require(abs(ep[i][side][j]-avg([ep[h][side][j] for h in keys]))<1e-13,"G")
                u,v = ep[i]["full"][j],ep[i]["one"][j]
                coeff.append(u+a*(v-u))
                test({"value":t["C"][j]},value=coeff[-1])
            x,y,z = coeff
            l2,l5 = [(x+y/r+z/(r*(r-1)))/(500/r) for r in (2,5)]
            p = (-3*x+.75*z)/500
            test(t,p=p,L2=l2,L5=l5,subsets=-3*x/500,noise=.75*z/500,ratio=z/x if x else "NA",
                 direction="A" if p<0 else "B" if p>0 else "tie")
            pred[i,k] = p
    size = len(configs)*len(scopes)*n
    rep = table("repeat",size,"config","scope","b")
    summary = table("summary",len(configs)*len(allkeys)*2,"config","scope","k")
    pairing = table("pairing",len(configs)*len(keys),"config","pair")
    z,loss = {},{}
    for cfg in configs:
        m,r = budget["config"][cfg]
        for i in scopes:
            rows = [rep[cfg,i,str(b)] for b in range(n)]
            if i in ids:
                target = fc["truth"][i]["mean"]
            else:
                u,v = i.split("-")
                target = fc["truth"][u]["mean"]-fc["truth"][v]["mean"]
            z[cfg,i] = [float(t["z"]) for t in rows]
            for b,t in enumerate(rows):
                test(t,m=m,r=r,reads=m*r,q=q,target=target,z=float(t["score"])-target)
                require(float(t["s"])+1e-14>=float(t["z"])**2 and
                        0<=int(t["nonpos"])<=int(t["floor"])<=q and
                        0<int(t["distinct"])<=m and 0<=int(t["duplicate"])<=m*(r-1),"counts")
                ref = rep[cfg,ids[0],str(b)]
                test(t,**{key:ref[key] for key in ("floor","nonpos","distinct","repeated","duplicate")})
                if i in keys:
                    test(t,z=z[cfg,u][b]-z[cfg,v][b],clip="NA")
                else:
                    require(0<=int(t["clip"])<=q,"clip")
            for k in ks:
                loss[cfg,i,k] = [a*a+(q-k)*(float(t["s"])-a*a)/(k*(q-1))
                                 for t,a in zip(rows,z[cfg,i])]
            if i in keys:
                a,d = z[cfg,u],z[cfg,v]
                same = avg(sq(sub(a,d)))
                cross = avg(sq(a))+avg(sq(d))-2*(fsum(a)*fsum(d)-fsum(x*y for x,y in zip(a,d)))/(n*(n-1))
                cov = (cross-same)/2
                avg_a,avg_d = avg(a),avg(d)
                sd = sqrt(fsum((x-avg_a)**2 for x in a)*fsum((x-avg_d)**2 for x in d))/(n-1)
                vals = [float(t["score"]) for t in rows]
                test(pairing[cfg,i],n=n,target=target,cov=cov,corr=cov/sd if sd else "NA",
                     same=same,cross=cross,reverse=sum(x*target<0 for x in vals),ties=vals.count(0.),
                     truth_ties=n if not target else 0,min_abs=min(map(abs,vals)))
        for k in ks:
            if len(ids)==3:
                loss[cfg,"G",k] = [avg(x) for x in zip(*(loss[cfg,key,k] for key in keys))]
            for i in allkeys:
                t = summary[cfg,i,str(k)]
                mse = avg(loss[cfg,i,k])
                L = ep[i]["risks"][str(k)]["L"+str(r)]
                test(t,n=n,mse=mse,rmse=sqrt(mse),L=L,mse_minus_L=mse-L)
                if k==q:
                    b2 = avg([avg(z[cfg,j])**2 for j in (keys if i=="G" else [i])])
                    test(t,bias2=b2,variance=mse-b2,var_minus_L=mse-b2-L,
                         bias=avg(z[cfg,i]) if i!="G" else "NA")
    if len(configs)<2:
        test(rec,verdict="incomplete")
        return audit
    comp = table("comparison",2*len(allkeys)+(5 if len(ids)==3 else 0),"scope","k")
    def stats(row,x,full=True,mode="max_abs"):
        size,a = len(x),avg(x)
        se = sqrt(fsum((v-a)**2 for v in x)/(size*(size-1)))
        lo,hi = a-3*se,a+3*se
        sign = "positive" if lo>0 else "negative" if hi<0 else "uncertain"
        test(row,mode,n=size,mean=a,se=se,lower=lo,upper=hi,sign=sign)
        if full:
            test(row,mode,neg=sum(v<0 for v in x),pos=sum(v>0 for v in x),tie=x.count(0.),
                 min_b=x.index(min(x)),max_b=x.index(max(x)),minimum=min(x),maximum=max(x))
        return sign
    for i in allkeys:
        for k in ks:
            x,y = loss["A",i,k],loss["B",i,k]
            row = comp[i,str(k)]
            stats(row,sub(x,y))
            a,b = rms(x),rms(y)
            test(row,rmse_A=a,rmse_B=b,drop=b-a,pct=100*(b-a)/b if b else "NA")
    if len(ids)<3:
        test(rec,verdict="incomplete")
        return audit
    p = pred["G",q]
    h = dict(h0=0.,h1=2*avg([pred[i,q] for i in ids]),h_short=-3*ep["G"]["full"][0]/500,
             h_scale=-.6*ep["G"]["risks"][str(q)]["L5"])
    test(fc["forecast"],p=p,**h)
    delta = sub(loss["A","G",q],loss["B","G",q])
    test(rec["errors"],**{i:x-avg(delta) for i,x in dict(h,p=p).items()})
    test(rec["task_mse"],**{h:(avg(loss[a,"G",q])+avg(loss[b,"P",q]))/2
                            for h,a,b in (("H","A","B"),("A","A","A"),("B","B","B"))})
    main = ("h0","h1","direction","h_short","h_scale","G")
    series = {i:[(p-x)**2-(t-x)**2 for x in delta] for i,t in h.items()}
    series["direction"] = [x if p<0 else -x if p>0 else 0. for x in delta]
    series["G"] = delta
    omit = table("leave_one",len(main)*n//c,"omit","scope")
    changes = config_changes = 0
    for block in range(-1,n//c):
        signs = {}
        for i,full in series.items():
            x = full if block<0 else full[:block*c]+full[(block+1)*c:]
            row = comp[i,str(q)] if block<0 else omit[str(block),i]
            signs[i] = stats(row,x,block<0,"max_gate" if i in h else "max_abs")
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
    task = ROOT/"reports/030/TASK.md"
    require(digest(task if task.exists() else ROOT/"CODEX_NEXT.md")==lock["task_sha256"],"task")
    result = rebuild(folder,data["result"],lock["budget"])
    require(result==data["public"],"public")
    return result


if __name__=="__main__":
    print(verify(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"reports/030"))
