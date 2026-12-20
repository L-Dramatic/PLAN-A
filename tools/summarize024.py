"""仅凭公开表和 Python 标准库复核 024。"""
from collections import Counter
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics as st

ROOT = Path(__file__).resolve().parents[1]/"reports"/"024"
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
    return g(200),g(400),g(200)-g(400)


def clip(x):
    return min(1.,max(-1.,x))


def h(x):
    return 6/math.pi*math.asin(clip(x)/2)


def verify_values(z,base,compare):
    check(z["valid"] in (0,1) and (z["valid"] or z["reason"]),"validity")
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


V = (.00951812285714393,.014000448072526428,.01903624571428786)
LO,HI = .011759285464835179,.016518346893407143
P = .0038623320170350084


def series(data,b,m,k):
    names = ("M",) if m==400 else ("L","Rhalf")
    vals = [[data[b,p,g][k] for g in GROUPS] for p in names]
    if any(None in r for r in vals):
        return None
    return (math.fsum(x for r in vals for x in r[:4])/(4*len(names)),
            math.fsum(r[4] for r in vals)/len(names))


def measure(grid,ids):
    rec = {}
    for k in ("C","theta","W","C_fixed"):
        for m in (200,400):
            pairs = [grid[k,m][i] for i in ids]
            rec[k+"_n"+str(m)] = len(pairs)-pairs.count(None)
            rec[k+"_g"+str(m)] = gap(pairs)
    z = rec["z"] = rec["C_g400"]
    if z is None:
        rec.update(dict.fromkeys("lower upper e0 e1 e2 abs0 abs1 abs2 outside".split()))
        rec.update(nearest="invalid",decision="incomplete")
    else:
        err = [abs(z-v) for v in V]
        for i in range(3):
            rec["e"+str(i)] = z-V[i]
            rec["abs"+str(i)] = err[i]
        tag = "tie" if z in (LO,HI) else "v"+str(err.index(min(err)))
        rec.update(lower=z-LO,upper=HI-z,nearest=tag,decision="retain" if tag=="v1" else "stop",
                   outside=abs(z-min(max(z,V[0]),V[2])))
    u,v = rec["theta_g200"],rec["theta_g400"]
    if None in (u,v):
        rec.update(dict.fromkeys("delta signed_error abs_error relative_error_pct zero_error double_error lower_p upper_p hit".split()))
    else:
        d = u-v
        rec.update(delta=d,signed_error=d-P,abs_error=abs(d-P),relative_error_pct=(d/P-1)*100,
                   zero_error=abs(d),double_error=abs(d-2*P),lower_p=d-P/2,upper_p=3*P/2-d,
                   hit=int(abs(d-P)<min(abs(d),abs(d-2*P))))
    for m in ("200","400"):
        a,b = rec["C_g"+m],rec["C_fixed_g"+m]
        rec["D"+m] = a-b if None not in (a,b) else None
    for prefix,k in (("D","D"),("fixed","C_fixed_g")):
        a,b = rec[k+"200"],rec[k+"400"]
        rec[prefix+"_same"] = abs(a-b) if None not in (a,b) else None
        rec[prefix+"_half"] = abs(a-2*b)/2 if None not in (a,b) else None
    return rec


def gap(rows):
    if not rows or None in rows:
        return None
    x,y = [math.fsum(v)/len(rows) for v in zip(*rows)]
    return 100*(x/y-1) if abs(y)>EPS else None


def rebuild(folder,record):
    errors = []
    def compare(x,y):
        if None in (x,y) or isinstance(x,str):
            check(x==y,"category or missing")
        else:
            errors.append(abs(x-y))
            check(errors[-1]<=EPS,f"mismatch {x} vs {y}")
    def match(row,values):
        for k,y in values.items():
            x = row[k] if k in ("nearest","decision") else parse(row[k])
            if k=="relative_error_pct" and None not in (x,y):
                compare(x*P/100,y*P/100)
            else:
                compare(x,y)
    keys = list(itertools.product(range(200),("M","L","Rhalf"),GROUPS))
    rows = table(folder,"repeat","b panel group",keys)
    data,unique,counts = {},{},Counter()
    for key in keys:
        b,p,g = key
        z = data[key] = {k:(v if k in ("panel","group","reason") else
            int(v) if k in COUNTS+["b","m","r","slice_id","multiplicity"] else parse(v))
            for k,v in rows[key].items()}
        check(z["m"]==(400 if p=="M" else 200) and z["r"]==(20 if g=="J" else 5),"shape")
        sid = z["slice_id"]
        vals = {k:v for k,v in z.items() if k not in
                ("b","panel","group","m","r","slice_id","multiplicity","W","C_fixed")}
        if vals["reason"].endswith("fixed_W_unavailable"):
            vals["reason"] = vals["reason"].removesuffix("fixed_W_unavailable").rstrip(",")
        check(unique.setdefault(sid,vals)==vals,"reuse")
        counts[sid] += 1
    check(set(unique)==set(range(2783)),"unique")
    check(seal([unique[i] for i in range(2783)])==record["values_sha256"],"slices")
    check(seal(list(data.values()))==record["rows_sha256"],"logical rows")
    for (b,p,g),z in data.items():
        check(z["multiplicity"]==counts[z["slice_id"]],"multiplicity")
        verify_values(z,data[b,p,"J"],compare)
    check(len({data[b,"M","J"]["slice_id"] for b in range(200)})==1,"P400")
    grid = {(k,m):[series(data,b,m,k) for b in range(200)] for k,m in itertools.product(SCORES,(200,400))}
    diag = table(folder,"diagnostics","score m",grid)
    for key,values in grid.items():
        d = [v[0]-v[1] for v in values if v is not None]
        match(diag[key],dict(n=len(d),g=gap(values),mean=st.mean(d) if d else None,
            sd=st.pstdev(d) if d else None,minimum=min(d,default=None),maximum=max(d,default=None),
            pos=sum(x>0 for x in d),neg=sum(x<0 for x in d),zero=d.count(0),
            B_mean=st.mean(x[0] for x in values) if len(d)==200 else None,
            P_mean=st.mean(x[1] for x in values) if len(d)==200 else None))
    gate = record["gate"]
    full = measure(grid,range(200))
    match(table(folder,"summary","",[()])[()],full)
    match({k:str(v) if v is not None else "" for k,v in gate["summary"].items()},full)
    for name,key,n in (("batches","batch",10),("leave_one","omit_b",200)):
        rows = table(folder,name,key,[(j,) for j in range(n)])
        for j in range(n):
            ids = [b for b in range(200) if (b!=j if n==200 else b//20==j)]
            match(rows[j,],measure(grid,ids))
    return dict(primary=full["decision"],nearest=full["nearest"],hit=full["hit"],
                comparisons=len(errors),max_abs_diff=max(errors))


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
    pred = lock["predictions"]
    check(pred["points"]==list(V) and pred["bounds"]==[LO,HI] and pred["p"]==P,"fixed")
    check(pred["median"]==.18777943860856183 and all(abs(x-pred[k])<EPS for x,k in
          zip(forecast(pred["median"]),("g200","g400","p"))),"theta forecast")
    result = rebuild(folder,c["record"])
    check(all(result[k]==c["public_rebuild"][k] for k in ("primary","nearest","hit","comparisons")),"public")
    return result


if __name__=="__main__":
    print(verify(ROOT))
