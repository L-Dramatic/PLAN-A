"""仅凭公开表和 Python 标准库复核 023。"""
from collections import Counter
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics as st

ROOT = Path(__file__).resolve().parents[1]/"reports"/"023"
GROUPS = ("I","B1","B2","B3","J")
SCORES = ("C","theta","rho","N","A","H","W","C_fixed")
COUNTS = "floor clip fallback invalid_q zero_g zero_v den_tiny den_nonpos z_nan z_inf valid".split()
EPS = 1e-12


def check(ok,label):
    if not ok:
        raise ValueError(label)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def seal(x):
    return sha(json.dumps(x,sort_keys=True,allow_nan=False).encode())


def parse(x):
    if x=="":
        return None
    v = float(x)
    check(math.isfinite(v),"nonfinite")
    return v


def index(rows,keys,want):
    output = {}
    for row in rows:
        key = tuple(row[k] if k in ("panel","group","score") else int(row[k]) for k in keys.split())
        check(key not in output,"duplicate")
        output[key] = row
    check(set(output)==set(want),"coverage")
    return output


def table(folder,name,keys,want):
    with (folder/(name+".csv")).open(encoding="utf8",newline="") as f:
        return index(csv.DictReader(f),keys,want)


def forecast(lam):
    def g(m):
        def term(r):
            t = lam/r
            return 1+t*(2+3*t)/(4*(m-1))+3*t**2/(4*m*(r-1))
        return 100*(term(5)/term(20)-1)
    return g(100),g(200),g(100)-g(200)


def clip(x):
    return min(1.,max(-1.,x))


def h(x):
    return 6/math.pi*math.asin(clip(x)/2)


def verify_values(z,base,compare):
    check(z["valid"] in (0,1) and bool(z["valid"])!=bool(z["reason"]),"validity")
    check(all(z[k] in range(2001) for k in COUNTS),"counts")
    if not z["valid"]:
        return
    m,r = z["m"],z["r"]
    n,k,u,rho,t,lam = (z[key] for key in ("N","K","U","rho","theta","lambda"))
    compare(u,n+3*(n-k)/(m-2))
    compare(t,math.fsum((z["amp_mean"]*rho,z["covariance"],z["clip_loss"])))
    f = 1. if abs(rho)<=EPS else t/rho
    compare(z["F"],f)
    compare(z["fallback"],int(abs(rho)<=EPS))
    v = lam/r
    beta = v*(2+3*v)/(4*(m-1))+3*v*v/(4*m*(r-1))
    compare(z["beta_m"],beta)
    compare(z["t"],v)
    for name,x,scale in (("C",u,f),("A",n,f),("H",u,f/(1+beta))):
        compare(z[name],h(2*math.sin(math.pi*clip(x)/6)*scale))
    if z["fallback"]:
        compare(z["W"],None)
        compare(z["C_fixed"],None)
    else:
        w = 2*math.sin(math.pi*clip(u)/6)/rho
        compare(z["W"],w)
        compare(z["C"],h(w*t))
        compare(z["C_fixed"],h(base["W"]*t) if base["W"] is not None else None)


def series(data,a,b,m,k):
    names = ("M",) if m==200 else ("L","Rhalf")
    v = [[data[a,b,p,g] for g in GROUPS] for p in names]
    if any(x[k] is None for panel in v for x in panel):
        return None
    z = [math.fsum(row[k] for row in col)/len(names) for col in zip(*v)]
    return math.fsum(z[:4])/4,z[4],min(z[:4])<z[4],all(x["floor"]==x["clip"]==0 for r in v for x in r)


def gap(v):
    if not v or None in v:
        return None
    x,y = (math.fsum(col)/len(v) for col in list(zip(*v))[:2])
    return 100*(x/y-1) if abs(y)>EPS else None


def judge(lines):
    if any(row["minimum"] is None for row in lines):
        main = "incomplete"
    else:
        main = "retain" if all(row["C_g200"]>0 and 1.5*row["C_g200"]<row["C_g100"]<
                               2.5*row["C_g200"] for row in lines) else "stop"
    flags = [x["hit"] for x in lines]
    return main, "untested" if None in flags else "hit" if all(flags) else "miss"


def rebuild(folder,record,p):
    errors = []
    def compare(x,y):
        if None in (x,y):
            check(x is y,"missing")
        else:
            errors.append(abs(x-y))
            check(errors[-1]<=EPS,f"mismatch {x} vs {y}")
    def match(row,stats):
        for key,val in stats.items():
            compare_metric(key,parse(row[key]),val,stats)
    def compare_metric(key,x,y,stats):
        # 很小的 g200 会放大浮点误差。倍数回乘分母核对，判据始终按原余量。
        if key=="factor" and None not in (x,y):
            compare(x*stats["C_g200"],stats["C_g100"])
        else:
            compare(x,y)
    keys = list(itertools.product(range(2),range(200),("M","L","Rhalf"),GROUPS))
    rows = table(folder,"repeat","a b panel group",keys)
    data,unique,counts,panels = {},{},Counter(),[set(),set()]
    for key in keys:
        a,b,panel,group = key
        z = data[key] = {k:(v if k in ("panel","group","reason") else
            int(v) if k in COUNTS+["a","b","m","r","slice_id","multiplicity"] else parse(v))
            for k,v in rows[key].items()}
        check(z["m"]==(200 if panel=="M" else 100) and z["r"]==(20 if group=="J" else 5),"shape")
        sid = z["slice_id"]
        vals = {k:v for k,v in z.items() if k not in
                ("a","b","panel","group","m","r","slice_id","multiplicity","W","C_fixed")}
        check(unique.setdefault(sid,vals)==vals,"reuse mismatch")
        counts[sid] += 1
        panels[a].add(sid)
    check(set(unique)==set(range(5557)) and [len(x) for x in panels]==[2775,2782],"unique")
    check(seal([unique[i] for i in range(5557)])==record["values_sha256"],"slice receipt")
    check(seal(list(data.values()))==record["rows_sha256"],"logical receipt")
    for (a,b,panel,group),z in data.items():
        check(z["multiplicity"]==counts[z["slice_id"]],"multiplicity")
        verify_values(z,data[a,b,panel,"J"],compare)
    for a in (0,1):
        check(len({data[a,b,"M","J"]["slice_id"] for b in range(200)})==1,"P200")
    grid = {(a,k,m):[series(data,a,b,m,k) for b in range(200)]
            for a,k,m in itertools.product(range(2),SCORES,(100,200))}
    diag = table(folder,"diagnostics","a score m",grid)
    for key,rows in grid.items():
        ok = [x for x in rows if x is not None]
        d = [x-y for x,y,_,_ in ok]
        match(diag[key],dict(n=len(d),g=gap(rows),mean=st.mean(d) if d else None,
            sd=st.stdev(d) if len(d)>1 else None,minimum=min(d,default=None),maximum=max(d,default=None),
            pos=sum(x>0 for x in d),neg=sum(x<0 for x in d),zero=d.count(0),
            any_lower=sum(x[2] for x in ok),clean=sum(x[3] for x in ok),
            B_mean=st.mean(x[0] for x in ok) if len(ok)==200 else None,
            P_mean=st.mean(x[1] for x in ok) if len(ok)==200 else None))
    def evaluate(a,ids):
        out = dict(a=a)
        for k in ("C","theta"):
            for m in (100,200):
                rows = [grid[a,k,m][b] for b in ids]
                out[f"{k}_n{m}"] = len(rows)-rows.count(None)
                out[f"{k}_g{m}"] = gap(rows)
        x,y = out["C_g100"],out["C_g200"]
        if None in (x,y):
            out.update(dict.fromkeys("positive lower upper minimum factor".split()))
        else:
            low,high = x-1.5*y,2.5*y-x
            out.update(positive=y,lower=low,upper=high,minimum=min(y,low,high),
                       factor=x/y if abs(y)>EPS else None)
        x,y = out["theta_g100"],out["theta_g200"]
        if None in (x,y):
            out.update(dict.fromkeys("delta signed_error abs_error zero_error double_error lower_p upper_p hit".split()))
        else:
            d = x-y
            out.update(delta=d,signed_error=d-p,abs_error=abs(d-p),zero_error=abs(d),double_error=abs(d-2*p),
                       lower_p=d-.5*p,upper_p=1.5*p-d,hit=int(abs(d-p)<min(abs(d),abs(d-2*p))))
        return out

    full = [evaluate(a,range(200)) for a in range(2)]
    summary = table(folder,"summary","a",[(0,),(1,)])
    batches = table(folder,"batches","a batch",itertools.product(range(2),range(10)))
    for a in (0,1):
        match(summary[a,],full[a])
        for k,v in full[a].items():
            compare_metric(k,record["gate"]["summary"][a][k],v,full[a])
        for j in range(10):
            row = evaluate(a,range(20*j,20*j+20))
            x,y = row["C_g100"],row["C_g200"]
            match(batches[a,j],dict(**row,C_diff=x-y if None not in (x,y) else None))
    leaves = table(folder,"leave_one","a omit_b",itertools.product(range(2),range(200)))
    restored = []
    for j in range(200):
        sub = [evaluate(a,[b for b in range(200) if b!=j]) for a in (0,1)]
        for a,row in enumerate(sub):
            rec = leaves[a,j]
            for k in ("positive","lower","upper","lower_p","upper_p"):
                row[k+"_flip"] = int(row[k]*full[a][k]<0) if None not in (row[k],full[a][k]) else None
            match(rec,row)
            check((rec["decision"],rec["theta_decision"])==judge(sub),"leave verdict")
            restored.append({k:(v if k in ("decision","theta_decision") else None if not v else
                                int(v) if k in ("a","omit_b","hit") or k.endswith("_flip")
                                or "_n" in k else parse(v)) for k,v in rec.items()})
    check(seal(restored)==record["leave_sha256"],"leave receipt")
    main,theta = judge(full)
    check((main,theta)==(record["gate"]["primary"],record["gate"]["theta"]),"decision")
    return dict(primary=main,theta=theta,comparisons=len(errors),max_abs_diff=max(errors))


def verify(folder):
    c = json.loads((folder/"checks.json").read_bytes())
    def digest(x):
        return sha((json.dumps(x,sort_keys=True,indent=2)+"\n").encode())
    lock = c["frozen"]
    check(digest(lock)==c["lock_sha256"]==c["inputs"]["lock"],"lock")
    check(lock["inputs"]==c["inputs"]["files"] and c["inputs"]["bank"]==lock["bank"],"inputs")
    check(seal(c["inputs"])==c["record"]["inputs_sha256"] and
          digest(c["record"])==c["decision_sha256"],"record")
    for f,pin in c["csv_sha256"].items():
        check(sha((folder/f).read_bytes())==pin,f)
    for name,lam in [("qnli",.18777943860856183),("cifar10",3.4301459729446515)]:
        z = lock["predictions"][name]
        check(z["lambda_median"]==lam and all(abs(x-z[k])<=EPS for x,k in
              zip(forecast(lam),("g100","g200","p"))),"forecast")
    result = rebuild(folder,c["record"],lock["predictions"]["qnli"]["p"])
    check(all(result[k]==c["public_rebuild"][k] for k in ("primary","theta","comparisons")),"public")
    return result


if __name__=="__main__":
    print(verify(ROOT))
