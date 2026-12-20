"""标准库离线复核 021，仅依赖 020、021 公开文件。"""
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics as st

ROOT = Path(__file__).resolve().parents[1]/"reports"
EPS = 1e-12
LABELS = ("swap","B1","B2","B3")
COUNTS = "floor clip fallback invalid_q zero_g zero_v den_tiny den_nonpos z_nan z_inf valid".split()
PAIRS = list(itertools.product(range(2),range(200)))


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def seal(x):
    return sha(json.dumps(x,sort_keys=True,allow_nan=False).encode())


def parse(x):
    if x=="":
        return None
    v = float(x)
    require(math.isfinite(v),"nonfinite")
    return v


def load(path):
    with path.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def index(rows,keys,want):
    result = {}
    for row in rows:
        k = tuple(row[x] if x in ("stage","score") else int(row[x]) for x in keys.split())
        require(k not in result,"duplicate")
        result[k] = row
    require(set(result)==set(want),"keys")
    return result


def bridge(x,f):
    def clip(t):
        return max(-1.,min(1.,t))
    return 6/math.pi*math.asin(clip(2*f*math.sin(math.pi*clip(x)/6))/2)


def validate(x,close):
    for k in COUNTS:
        require(x[k] in range(2001),k)
    require(x["valid"] in (0,1) and bool(x["reason"])!=bool(x["valid"]),"valid flag")
    if not x["valid"]:
        return
    n,k,u,rho,theta,lam = (x[k] for k in "N K U rho theta lambda".split())
    require(lam>=0 and x["invalid_q"]==0,"validity")
    close(u,(201*n-3*k)/198)
    close(theta,x["amp_mean"]*rho+x["covariance"]+x["clip_loss"])
    f = theta/rho if abs(rho)>EPS else 1.
    close(x["F"],f)
    close(x["fallback"],int(abs(rho)<=EPS))
    t = lam/5
    close(t,x["t"])
    close(x["C"],bridge(u,f))
    close(x["A"],bridge(n,f))
    close(x["D"],bridge(n,math.sqrt(1+t)))
    close(x["L"],x["C"]*198/199)
    for m,key,label in ((200,"beta_m","H"),(100,"beta_100","G")):
        z = t*(2+3*t)/(4*(m-1))+3*t*t/(16*m)
        close(x[key],z)
        close(x[label],bridge(u,f/(1+z)))


def cells(data,score,ids):
    g,n = {},{}
    for a,k in itertools.product(range(2),repeat=2):
        group = "swap" if k!=a else "I"
        pairs = [(data[a,b,group][score],data[a,b,"J"][score]) for b in ids
                 if data[a,b,group]["valid"] and data[a,b,"J"]["valid"]]
        n[f"n{a}{k}"] = len(pairs)
        denom = math.fsum(y for _,y in pairs)/len(ids)
        g[a,k] = (100*((math.fsum(x for x,_ in pairs)/len(ids))/denom-1)
                  if len(pairs)==len(ids) and abs(denom)>EPS else None)
    record = dict(**n,**{f"g{a}{k}":x for (a,k),x in g.items()})
    if None in g.values():
        return dict(**record,**dict.fromkeys("original swapped e0 e1 seed subset interaction neg_swapped minimum".split()))
    p,q = g[0,1]-g[0,0],g[1,1]-g[1,0]
    v,w = g[1,0]-g[0,0],g[1,1]-g[0,1]
    return dict(**record,original=g[1,1]-g[0,0],swapped=g[1,0]-g[0,1],e0=p,e1=q,
                seed=(p+q)/2,subset=(v+w)/2,interaction=w-v,neg_swapped=g[0,1]-g[1,0],
                minimum=min(p,q,g[0,1]-g[1,0]))


def judge(x):
    if x["minimum"] is None:
        return "incomplete"
    return "retain" if x["e0"]>0 and x["e1"]>0 and x["swapped"]<0 else "stop"


def rebuild(folder,gate,blocks):
    errors = []
    def close(a,b):
        if None in (a,b):
            require(a is b,"missing")
        else:
            errors.append(abs(a-b))
            require(errors[-1]<=EPS,f"{a} vs {b}")
    def match(record,stats):
        for k,x in stats.items():
            close(parse(record[k]),x)
    old = index([x for x in load(ROOT/"020/repeat.csv") if x["method"]=="S"],
                "stream b r",itertools.product(range(2),range(200),(5,20)))
    data = {}
    for (a,b,r),x in old.items():
        require(x["m"]=="200","old m")
        data[a,b,"I" if r==5 else "J"] = {k:parse(x[k]) for k in ("C","N","H","G","valid")}
    raw = index(load(folder/"repeat.csv"),"stream b stage",
                itertools.product(range(2),range(200),LABELS))
    for stage in LABELS:
        values = []
        for a,b in PAIRS:
            row = raw[a,b,stage]
            require("R" not in row and row["m"]=="200" and row["r"]=="5","design")
            z = {k:(v if k=="reason" else int(v) if k in COUNTS else parse(v))
                 for k,v in row.items() if k not in ("stream","b","stage","m","r")}
            validate(z,close)
            values.append(z)
            data[a,b,stage] = z
        receipt = gate["swap"] if stage=="swap" else blocks[stage]
        require(receipt["count"]==len(values) and receipt["values_sha256"]==seal(values),"receipt")
    stats = index(load(folder/"summary.csv"),"score",[(k,) for k in "CNHG"])
    cov = index(load(folder/"covariance.csv"),"stream",[(0,),(1,)])
    changes = index(load(folder/"changes.csv"),"stream",[(0,),(1,)])
    for a in (0,1):
        d = {}
        for b in range(200):
            z = [data[a,b,key] for key in (("I","swap") if a==0 else ("swap","I"))]
            if all(v["valid"] for v in z):
                d[b] = z[1]["C"]-z[0]["C"]
        t = list(d.values())
        match(changes[a,],dict(n=len(d),mean=st.mean(t) if t else None,sd=st.stdev(t) if len(t)>1 else None,
            positive=sum(x>0 for x in t),negative=sum(x<0 for x in t),zero=t.count(0),
            minimum=min(t,default=None),maximum=max(t,default=None),min_b=min(d,key=d.get) if d else None))
    for score in "CNHG":
        result = cells(data,score,range(200))
        ratios = []
        for a in (0,1):
            draws,den = [],[]
            for b in range(200):
                x = [data[a,b,key] for key in ("I","B1","B2","B3","J")]
                if all(v["valid"] for v in x):
                    draws.append([v[score] for v in x[:4]])
                    den.append(x[4][score])
            n = len(draws)
            result[f"block_n{a}"] = n
            avg = st.mean([st.mean(v) for v in draws]) if n==200 else None
            ratios.append(100*(avg/st.mean(den)-1) if n==200 and abs(st.mean(den))>EPS else None)
            if score=="C":
                z = [[v[j]-y for v,y in zip(draws,den)] for j in range(4)]
                mat = {f"c{i}{j}":st.covariance(z[i],z[j]) if n==200 else None
                       for i,j in itertools.product(range(4),repeat=2)}
                tr = sum(mat[f"c{i}{i}"] for i in range(4)) if n==200 else None
                var = st.variance([st.mean(line) for line in zip(*z)]) if n==200 else None
                if n==200:
                    close(16*var,math.fsum(mat.values()))
                match(cov[a,],dict(**mat,n=n,trace=tr,var_mean=var,ratio=16*var/tr if tr else None))
        delta = ratios[1]-ratios[0] if None not in ratios else None
        rel = abs(delta/result["original"]) if score=="C" and result["original"] and delta is not None else None
        match(stats[score,],dict(**result,block0=ratios[0],block1=ratios[1],block_diff=delta,C_abs_ratio=rel))

    full = cells(data,"C",range(200))
    diag = {int(x["stream"]):100*float(x["g"]) for x in load(ROOT/"020/summary.csv")
            if x["method"]=="S" and x["score"]=="C"}
    decision = judge(full)
    if any(full[f"g{a}{a}"] is None or abs(full[f"g{a}{a}"]-diag[a])>EPS for a in range(2)):
        decision = "incomplete"
    require(gate["primary"]["decision"]==decision,"decision")
    for key,x in full.items():
        close(gate["primary"][key],x)
    leaves = index(load(folder/"leave_one.csv"),"omit_b",[(b,) for b in range(200)])
    restored = []
    for j in range(200):
        rec = leaves[j,]
        sub = cells(data,"C",[b for b in range(200) if b!=j])
        for k in ("e0","e1","neg_swapped"):
            sub[k+"_flip"] = int(sub[k]*full[k]<0) if None not in (sub[k],full[k]) else None
        match(rec,sub)
        require(judge(sub)==rec["decision"],"omit")
        restored.append({k:(v if k=="decision" else None if not v else
                            int(v) if k.startswith("n0") or k.startswith("n1") or k=="omit_b"
                            or k.endswith("_flip") else parse(v)) for k,v in rec.items()})
    require(seal(restored)==gate["leave_sha256"],"leave hash")
    return dict(comparisons=len(errors),max_abs_diff=max(errors),decision=decision)


def verify(folder):
    c = json.loads((folder/"checks.json").read_bytes())
    def digest(x):
        return sha((json.dumps(x,sort_keys=True,indent=2)+"\n").encode())
    require(digest(c["frozen"])==c["lock_sha256"]==c["gate"]["binding"],"lock")
    require(digest(c["gate"])==c["verified"]["decision_sha256"],"decision hash")
    for f,pin in c["csv_sha256"].items():
        require(sha((folder/f).read_bytes())==pin,f)
    for f,pin in c["frozen"]["history"].items():
        require(sha((ROOT/f).read_bytes())==pin,f)
    old = json.loads((ROOT/"020/checks.json").read_bytes())
    require(sha((ROOT/"020/summary.csv").read_bytes())==old["csv_sha256"]["summary.csv"],"old summary")
    require(sum(c["frozen"]["overlap_counts"])==200,"overlap")
    result = rebuild(folder,c["gate"],c["verified"]["blocks"])
    require(result["decision"]==c["public_rebuild"]["decision"] and
            result["comparisons"]==c["public_rebuild"]["comparisons"],"public rebuild")
    return result


if __name__=="__main__":
    print(verify(ROOT/"021"))
