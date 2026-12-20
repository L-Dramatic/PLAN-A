"""第 020 轮独立复算。仅使用 Python 3.11+ 标准库和公开文件。"""
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics as st

ROOT = Path(__file__).resolve().parents[1]/"reports"
CELLS = list(itertools.product("ST", (0,1)))
GRID = set(itertools.product("ST", (5,20), (0,1), range(200)))
LABELS = ["C","A","H","G","L","D","theta"]
EPS = 1e-12


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def parse(raw):
    if raw=="":
        return None
    x = float(raw)
    require(math.isfinite(x), "nonfinite")
    return x


def index(rows, fields, expected):
    result = {}
    for row in rows:
        key = tuple(row[x] if x in ("score","method") else int(row[x]) for x in fields.split())
        require(key not in result, "duplicate key")
        result[key] = row
    require(set(result)==expected, "key coverage")
    return result


def read(path, names, expected):
    with path.open(encoding="utf8", newline="") as f:
        return index(csv.DictReader(f), names, expected)


def bridge(x, f):
    if x is None or f is None:
        return None
    def clip(z):
        return min(1.,max(-1.,z))
    return 6*math.asin(.5*clip(2*f*math.sin(clip(x)*math.pi/6)))/math.pi


def term(m, r, t):
    return t*(2+3*t)/(4*(m-1)) + 3*t**2/(4*m*(r-1))


def validate(row, ref, compare):
    d = {k:parse(v) for k,v in row.items() if k not in ("method","reason")}
    r = int(d["r"])
    require(d["m"]==200 and r in (5,20), "design")
    compare(d["R"], ref)
    for k in "floor clip invalid_q zero_g zero_v den_tiny den_nonpos z_nan z_inf".split():
        require(d[k] in range(2001), k)
    require(d["den_tiny"]<=d["z_nan"], "tiny")
    n,k,u,rho,theta,f,lam = (d[x] for x in "N K U rho theta F lambda".split())
    if None not in (n,k):
        compare(d["U"], (201*n-3*k)/198)
    if None not in (rho,theta):
        compare(theta, math.fsum((d["amp_mean"]*rho,d["covariance"],d["clip_loss"])))
        compare(d["fallback"], int(abs(rho)<=EPS))
        compare(f, theta/rho if abs(rho)>EPS else 1.)
    t = lam/r if lam is not None and lam>=0 else None
    compare(d["t"],t)
    for field,size,name in [("beta_m",200,"H"),("beta_100",100,"G")]:
        beta = term(size,r,t) if t is not None else None
        compare(d[field],beta)
        compare(d[name],bridge(u,f/(1+beta)) if None not in (beta,f) else None)
    c = bridge(u,f)
    compare(d["C"],c)
    compare(d["A"],bridge(n,f))
    compare(d["L"],c*198/199 if c is not None else None)
    compare(d["D"],bridge(n,math.sqrt(1+t)) if t is not None else None)
    missing = {key for key,v in d.items() if v is None and key!="R"}
    if lam is not None and lam<0:
        missing.add("negative_lambda")
    if d["invalid_q"]:
        missing.add("invalid_query")
    require(d["valid"]==int(not missing) and set(filter(None,row["reason"].split(",")))==missing,
            "validity")
    return d


def rms(z):
    return math.sqrt(st.mean(x*x for x in z)) if z else None


def mean_gap(a,b):
    return st.mean(a)/st.mean(b)-1 if b and abs(st.mean(b))>EPS else None


def margins(v, complete):
    c,h,g = v
    if not complete or None in v:
        return dict(c_positive=None, vs_C=None, vs_G=None, minimum=None, passed=None)
    x,y = abs(c)-abs(h),abs(g)-abs(h)
    return dict(c_positive=c, vs_C=x, vs_G=y, minimum=min(c,x,y),
                passed=int(c>0 and abs(h)<abs(c) and abs(h)<abs(g)))


def independent_scores(rows, name):
    pairs = [(x[name]-x["R"], x["C"]-x["R"]) for x in rows if x["valid"] and x["R"] is not None]
    changes = [abs(a)-abs(b) for a,b in pairs]
    out = dict(n=len(pairs), smaller=sum(v < -EPS for v in changes),
               ties=sum(abs(v)<=EPS for v in changes), larger=sum(v>EPS for v in changes))
    for idx,prefix in enumerate(("","base_")):
        z = [pair[idx] for pair in pairs]
        out[prefix+"bias"] = st.mean(z) if z else None
        out[prefix+"bias_sq"] = st.mean(z)**2 if z else None
        out[prefix+"var_pop"] = st.pvariance(z) if z else None
        out[prefix+"sd"] = st.stdev(z) if len(z)>1 else None
        out[prefix+"rmse"] = rms(z)
    x,y = out["rmse"],out["base_rmse"]
    out.update(delta=x-y if pairs else None, reduction=(y-x)/y if y else None,
               mse_delta=st.mean(a*a-b*b for a,b in pairs) if pairs else None,
               bias_sq_gain=out["base_bias_sq"]-out["bias_sq"] if pairs else None,
               var_gain=out["base_var_pop"]-out["var_pop"] if pairs else None)
    return out


def rebuild(folder):
    old = read(ROOT/"019/repeat.csv", "method r stream b", GRID)
    raw = read(folder/"repeat.csv", "method r stream b", GRID)
    gaps = read(folder/"summary.csv", "method stream score",
                {(*k,x) for k in CELLS for x in LABELS})
    scores = read(folder/"scores.csv", "method r stream score",
                  set(itertools.product("ST",(5,20),(0,1),"AHGLD")))
    leaves = read(folder/"leave_one.csv", "method stream omit_b",
                  {(*k,b) for k in CELLS for b in range(200)})
    scale = read(folder/"scale.csv", "method stream m",
                 {(*k,m) for k in CELLS for m in (100,200)})
    errors = []
    def compare(x,y):
        if None in (x,y):
            require(x is y,"missing")
        else:
            errors.append(abs(x-y))
            require(errors[-1]<=EPS,f"mismatch {x} vs {y}")
    def match(record, stats):
        for k,v in stats.items():
            compare(parse(record[k]),v)
    data = {}
    for key in sorted(GRID):
        method,r,s,b = key
        ref = parse(old[key]["R"])
        require(ref==parse(old[method,5,0,b]["R"]), "historical pairing")
        z = data[key] = validate(raw[key],ref,compare)
        if method=="T":
            for col in ("lambda","t","beta_m","beta_100","amp_mean","floor","zero_v",
                        "den_tiny","den_nonpos","z_nan","z_inf"):
                compare(z[col],data["S",r,s,b][col])

    gates = []
    for method,s in CELLS:
        block = {r:[data[method,r,s,b] for b in range(200)] for r in (5,20)}
        for r in block:
            for k in "AHGLD":
                stats = independent_scores(block[r],k)
                match(scores[method,r,s,k],stats)
                if stats["n"]:
                    compare(-stats["mse_delta"],stats["bias_sq_gain"]+stats["var_gain"])
        ids = [b for b in range(200) if block[5][b]["valid"] and block[20][b]["valid"]]
        gs = {}
        for k in LABELS:
            a,c = [[block[r][b][k] for b in ids] for r in (5,20)]
            diff = [x-y for x,y in zip(a,c)]
            gs[k] = mean_gap(a,c)
            match(gaps[method,s,k],dict(n=len(ids), mean5=st.mean(a) if ids else None,
                  mean20=st.mean(c) if ids else None, g=gs[k], diff_mean=st.mean(diff) if ids else None,
                  diff_rms=rms(diff), diff_sd=st.stdev(diff) if len(ids)>1 else None,
                  positive=sum(x>0 for x in diff), negative=sum(x<0 for x in diff), zero=diff.count(0)))
        compare(gs["L"],gs["C"])
        for m in (100,200):
            # 仅用于量级对照，绝不作为行预测。
            theory = (1+term(m,5,3.43/5))/(1+term(m,20,3.43/20))-1
            obs = (mean_gap(*[[float(old[method,r,s,b]["C"]) for b in range(200)] for r in (5,20)])
                   if m==100 else gs["C"])
            match(scale[method,s,m],dict(theory=theory,observed=obs,
                  residual=obs-theory if obs is not None else None))
        full = margins([gs[k] for k in "CHG"],len(ids)==200)
        gates.append(dict(method=method,stream=s,n=len(ids),**full))
        for j in range(200):
            keep = [b for b in ids if b!=j]
            sub = [mean_gap(*[[block[r][b][k] for b in keep] for r in (5,20)]) for k in "CHG"]
            out = margins(sub,len(keep)==199)
            for k in ("c_positive","vs_C","vs_G"):
                out[k+"_flip"] = int(full[k]*out[k]<0) if None not in (full[k],out[k]) else None
            match(leaves[method,s,j],dict(n=len(keep),g_C=sub[0],g_H=sub[1],g_G=sub[2],**out))
    flags = [x["passed"] for x in gates if x["method"]=="S"]
    decision = "incomplete" if None in flags else "retain" if flags==[1,1] else "stop"
    return dict(decision=decision,gates=gates,comparisons=len(errors),max_abs_diff=max(errors))


def check_gate(actual, saved):
    require(actual["decision"]==saved["decision"],"decision")
    for a,b in zip(actual["gates"],saved["gates"],strict=True):
        for k,x in a.items():
            y = b[k]
            require(x==y or (None not in (x,y) and k!="method" and abs(x-y)<=EPS),k)


def verify(folder):
    record = json.loads((folder/"checks.json").read_bytes())
    def sha(blob):
        return hashlib.sha256(blob).hexdigest()
    lock = record["frozen"]
    require(sha((json.dumps(lock,sort_keys=True,indent=2)+"\n").encode())==
            record["lock_sha256"]==record["receipt"]["binding"],"lock")
    for f,h in record["csv_sha256"].items():
        require(sha((folder/f).read_bytes())==h,f)
    require(sha((ROOT/"019/repeat.csv").read_bytes())==lock["repeat019"],"history")
    # 在不读取私有断点的情况下，将公开行还原为连接参考之前的预测。
    table = read(folder/"repeat.csv","method r stream b",GRID)
    ints = set("m r stream b floor clip fallback invalid_q zero_g zero_v den_tiny den_nonpos z_nan z_inf valid".split())
    def restore(k,v):
        if k in ("method","reason"):
            return v
        if v=="":
            return None
        return int(v) if k in ints else parse(v)
    predictions = [{k:restore(k,v) for k,v in table[key].items() if k!="R"} for key in sorted(GRID)]
    require(sha(json.dumps(predictions,sort_keys=True).encode())==record["receipt"]["rows_sha256"],
            "pre-reference predictions")
    ints.update("n positive negative zero omit_b passed c_positive_flip vs_C_flip vs_G_flip".split())
    for filename,key,order,digest_key in [
        ("summary","method stream score", [(*k,x) for k in CELLS for x in LABELS],"summary_sha256"),
        ("leave_one","method stream omit_b", [(*k,b) for k in CELLS for b in range(200)],"leave_sha256")
    ]:
        grid = read(folder/(filename+".csv"),key,set(order))
        lines = [{k:(v if k=="score" else restore(k,v)) for k,v in grid[item].items()} for item in order]
        require(sha(json.dumps(lines,sort_keys=True).encode())==record["primary"][digest_key],filename)
    require(sha(json.dumps(record["receipt"],sort_keys=True).encode())==
            record["primary"]["receipt_sha256"],"receipt")
    require(sha((json.dumps(record["primary"],sort_keys=True,indent=2)+"\n").encode())==
            record["primary_sha256"],"pre-reference decision")
    result = rebuild(folder)
    check_gate(result,record["primary"])
    check_gate(result,record["public_rebuild"])
    return result


if __name__=="__main__":
    print(json.dumps(verify(ROOT/"020"),indent=2))
