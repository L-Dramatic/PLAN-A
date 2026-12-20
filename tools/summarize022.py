"""022 独立复核。只读公开文件，Python 3.11+ 标准库。"""
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics as st

ROOT = Path(__file__).resolve().parents[1]/"reports"
EPS = 1e-12
GROUPS = ("I","B1","B2","B3","J")
PANELS = ("M","L","Rhalf")
PAIRS = list(itertools.product(range(2),range(200)))
NEW = [(p,k) for p in PANELS for k in GROUPS if p!="M" or k not in ("I","J")]
COUNTS = "floor clip fallback invalid_q zero_g zero_v den_tiny den_nonpos z_nan z_inf valid".split()
SCORES = ("rho","theta","N","A","C","H")


def check(ok,label):
    if not ok:
        raise ValueError(label)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def seal(x):
    return sha(json.dumps(x,sort_keys=True,allow_nan=False).encode())


def num(x):
    if x=="":
        return None
    a = float(x)
    check(math.isfinite(a),"nonfinite")
    return a


def read(path):
    with path.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def index(rows,keys,expected):
    out = {}
    for x in rows:
        key = tuple(int(x[k]) if k in ("stream","omit_b","b","m","r") else x[k] for k in keys.split())
        check(key not in out,"duplicate")
        out[key] = x
    check(set(out)==set(expected),"key mismatch")
    return out


def bridge(x,f):
    def clip(t):
        return min(1.,max(-1.,t))
    return 6/math.pi*math.asin(clip(2*f*math.sin(math.pi*clip(x)/6))/2)


def validate(x,m,r,compare):
    check(all(x[k] in range(2001) for k in COUNTS),"counts")
    check(x["valid"] in (0,1) and bool(x["reason"])!=bool(x["valid"]),"validity")
    if not x["valid"]:
        return
    n,k,u,rho,theta,lam = (x[v] for v in "N K U rho theta lambda".split())
    compare(u,n+3*(n-k)/(m-2))
    compare(theta,math.fsum((x["amp_mean"]*rho,x["covariance"],x["clip_loss"])))
    compare(x["fallback"],int(abs(rho)<=EPS))
    f = theta/rho if abs(rho)>EPS else 1.
    compare(x["F"],f)
    check(lam>=0 and x["invalid_q"]==0,"query")
    t = lam/r
    z = t*(2+3*t)/(4*(m-1))+3*t**2/(4*m*(r-1))
    compare(x["t"],t)
    compare(x["beta_m"],z)
    compare(x["C"],bridge(u,f))
    compare(x["A"],bridge(n,f))
    compare(x["H"],bridge(u,f/(1+z)))


def mean(z):
    return math.fsum(z)/len(z) if z else None


def pair(data,s,b,m,key):
    panels = ("L","Rhalf") if m==100 else ("M",)
    row = [[data[s,b,p,k] for k in GROUPS] for p in panels]
    clean = all(x["floor"]==0 and x["clip"]==0 for panel in row for x in panel)
    if any(x[key] is None for panel in row for x in panel):
        return None
    groups = [mean([x[key] for x in group]) for group in zip(*row)]
    return mean(groups[:4]),groups[4],min(groups[:4])<groups[4],clean


def gap(rows):
    if not rows or None in rows:
        return None
    x,y = (mean(list(v)) for v in list(zip(*rows))[:2])
    return 100*(x/y-1) if abs(y)>EPS else None


def decision(a,b):
    if None in (a,b):
        return dict.fromkeys(("positive","lower","upper","minimum","factor"))
    v = b,a-1.5*b,2.5*b-a
    return dict(positive=b,lower=v[1],upper=v[2],minimum=min(v),factor=a/b if abs(b)>EPS else None)


def outcome(lines):
    if any(z["minimum"] is None for z in lines):
        return "incomplete"
    return "retain" if all(0<z["g200"] and 1.5*z["g200"]<z["g100"]<2.5*z["g200"] for z in lines) else "stop"


def diagnostic(v):
    def counts(d):
        return dict(n=len(d),pos=sum(x>0 for x in d),neg=sum(x<0 for x in d),zero=d.count(0))
    ok = [x for x in v if x is not None]
    d = [x-y for x,y,_,_ in ok]
    clean = [x-y for x,y,_,flag in ok if flag]
    quant = st.quantiles(d,n=100,method="inclusive") if len(d)>1 else (d or [None])*99
    return dict(**counts(d),g=gap(v),mean=mean(d),sd=st.stdev(d) if len(d)>1 else None,
        minimum=min(d,default=None),maximum=max(d,default=None),any_lower=sum(x[2] for x in ok),
        B_mean=mean([x[0] for x in ok]) if len(ok)==200 else None,
        P_mean=mean([x[1] for x in ok]) if len(ok)==200 else None,
        **{f"q{i:02}":quant[i-1] for i in (5,25,50,75,95)},
        **{"clean_"+k:y for k,y in counts(clean).items()})


def rebuild(folder,receipt,gate):
    errors = []
    def compare(x,y):
        if None in (x,y):
            check(x is y,"missing")
        else:
            errors.append(abs(x-y))
            check(errors[-1]<=EPS,f"{x} vs {y}")
    def match(row,stats):
        for k,v in stats.items():
            compare(num(row[k]),v)
    raw = index(read(folder/"repeat.csv"),"stream b panel group",
                [(s,b,p,k) for p,k in NEW for s,b in PAIRS])
    hist = read(ROOT/"020/repeat.csv")
    old = {method:index([x for x in hist if x["method"]==method],"stream b r",
                        [(s,b,r) for s,b in PAIRS for r in (5,20)]) for method in ("S","T")}
    source = index([x for x in read(ROOT/"021/repeat.csv") if x["stage"]!="swap"],"stream b stage",
                   [(s,b,k) for s,b in PAIRS for k in GROUPS[1:4]])
    data,ordered = {},[]
    for p,k in NEW+[("M","I"),("M","J")]:
        r,m = (20 if k=="J" else 5),(200 if p=="M" else 100)
        fresh = (p,k) in NEW
        for s,b in PAIRS:
            row = raw[s,b,p,k] if fresh else old["T"][s,b,r]
            check(int(row["m"])==m and int(row["r"])==r and (not fresh or "R" not in row),"panel")
            z = {key:(v if key=="reason" else int(v) if key in COUNTS else num(v))
                 for key,v in row.items() if key not in ("method","stream","b","panel","group","m","r","R")}
            validate(z,m,r,compare)
            data[s,b,p,k] = z
            if fresh:
                ordered.append(z)
            if p=="M":
                prior = source[s,b,k] if fresh else old["S"][s,b,r]
                for name in "lambda amp_mean floor zero_v den_tiny den_nonpos z_nan z_inf".split():
                    compare(z[name],num(prior[name]))
    check(seal(ordered)==receipt["values_sha256"] and len(ordered)==receipt["new"]==5200 and
          len(data)==receipt["total"]==6000 and receipt["noise_pairs"]==2000,"receipt")
    counts = index(read(folder/"counts.csv"),"stream panel group",itertools.product(range(2),PANELS,GROUPS))
    for (s,p,k),row in counts.items():
        match(row,dict(n=200,**{key:sum(data[s,b,p,k][key] for b in range(200)) for key in COUNTS}))
    paired = {(s,m,k):[pair(data,s,b,m,k) for b in range(200)]
              for s,m,k in itertools.product(range(2),(100,200),SCORES)}
    def full(s,omit):
        z = dict(stream=s)
        for m in (100,200):
            rows = [x for b,x in enumerate(paired[s,m,"C"]) if b!=omit]
            z[f"n{m}"] = len(rows)-rows.count(None)
            z[f"g{m}"] = gap(rows)
        return dict(**z,**decision(z["g100"],z["g200"]))
    actual = [full(s,None) for s in range(2)]
    table = index(read(folder/"summary.csv"),"stream",[(0,),(1,)])
    for s,z in enumerate(actual):
        match(table[s,],z)
        for k,v in z.items():
            compare(gate["primary"]["streams"][s][k],v)
    check(outcome(actual)==gate["primary"]["decision"],"primary")
    leaves = index(read(folder/"leave_one.csv"),"stream omit_b",PAIRS)
    restore = []
    for b in range(200):
        sub = [full(s,b) for s in range(2)]
        for s,z in enumerate(sub):
            row = leaves[s,b]
            for key in ("positive","lower","upper"):
                z[key+"_flip"] = int(z[key]*actual[s][key]<0) if None not in (z[key],actual[s][key]) else None
            match(row,z)
            check(row["decision"]==outcome(sub),"leave decision")
            restore.append({k:(v if k=="decision" else None if not v else
                            int(v) if k in ("stream","omit_b","n100","n200") or k.endswith("_flip")
                            else num(v)) for k,v in row.items()})
    check(seal(restore)==gate["leave_sha256"],"leave hash")

    diag = index(read(folder/"diagnostics.csv"),"stream m score",paired)
    for (s,m,k),v in paired.items():
        x,y = gap(paired[s,100,k]),gap(paired[s,200,k])
        match(diag[s,m,k],dict(**diagnostic(v),g100_minus_g200=x-y if None not in (x,y) else None))
    refs = [num(old["T"][0,b,20]["R"]) for b in range(200)]
    for (s,b,r),x in old["T"].items():
        check(num(x["R"])==refs[b],"old R")
    scores = index(read(folder/"reference.csv"),"stream m score path",
                   itertools.product(range(2),(100,200),"CH","BP"))
    for (s,m,k,kind),row in scores.items():
        idx = 0 if kind=="B" else 1
        e = [x[idx]-r for x,r in zip(paired[s,m,k],refs) if x is not None and r is not None]
        match(row,dict(n=len(e),bias=mean(e),sd=st.stdev(e) if len(e)>1 else None,
                       rmse=math.sqrt(mean([x*x for x in e])) if e else None))
    return dict(comparisons=len(errors),max_abs_diff=max(errors),decision=outcome(actual))


def verify(folder):
    c = json.loads((folder/"checks.json").read_bytes())
    def digest(x):
        return sha((json.dumps(x,sort_keys=True,indent=2)+"\n").encode())
    check(digest(c["frozen"])==c["lock_sha256"]==c["receipt"]["binding"],"lock")
    check(digest(c["gate"])==c["decision_sha256"] and
          seal(c["receipt"])==c["gate"]["receipt_sha256"],"gate")
    for f,pin in c["csv_sha256"].items():
        check(sha((folder/f).read_bytes())==pin,f)
    for f,pin in c["frozen"]["history"].items():
        check(sha((ROOT/f).read_bytes())==pin,f)
    result = rebuild(folder,c["receipt"],c["gate"])
    check(result["decision"]==c["public_rebuild"]["decision"] and
          result["comparisons"]==c["public_rebuild"]["comparisons"],"rebuild")
    return result


if __name__=="__main__":
    print(verify(ROOT/"022"))
