"""只读 026 公开表，使用标准库逐项复算。"""
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]/"reports"/"026"
METHODS = ("T","T_F","T_beta","T_L","T_J")


def check(ok,label):
    if not ok:
        raise ValueError(label)


def index(folder,name,keys):
    result = {}
    with (folder/(name+".csv")).open(encoding="utf8",newline="") as f:
        for row in csv.DictReader(f):
            key = tuple(int(row[k]) if k in ("b","omit") else row[k] for k in keys.split())
            check(key not in result,"duplicate")
            result[key] = row
    return result


def avg(x):
    return math.fsum(x)/len(x)


def var(x):
    mu = avg(x)
    return math.fsum((u-mu)**2 for u in x)/(len(x)-1)


def risk(raw,moment,q):
    z,l,h,single = map(list,zip(*raw))
    n = len(z)
    def u(x):
        return (math.fsum(x)**2-math.fsum(t*t for t in x))/(n*(n-1))
    def mse(x):
        return math.fsum(t*t for t in x)/n
    ind = (avg(single)-moment)*n/(n-1)/q
    cross = var(z)-ind
    K = (math.fsum(l)*math.fsum(h)-math.fsum(x*y for x,y in zip(l,h)))/(n*(n-1))
    shared,independent = mse(z),u(z)+ind
    check(abs((u(l)+u(h)+2*K)/4-u(z))<1e-12 and abs(shared-u(z)-ind-cross)<1e-12,"decompose")
    return dict(U=u(z),U_lo=u(l),U_hi=u(h),K=K,V_ind=ind,V_cross=cross,R_ind=independent,
                R_shared=shared,rmse=math.sqrt(shared),ind_rmse=math.sqrt(independent) if independent>0 else None,
                bias=avg(z),bias_lo=avg(l),bias_hi=avg(h),opposite=int(avg(l)*avg(h)<0),
                rmse_lo=math.sqrt(mse(l)),rmse_hi=math.sqrt(mse(h)),single_mse=avg(single))


def comparison(j,h,errors,idx,name):
    delta = [errors["T_J"][b][0]**2-errors[name][b][0]**2 for b in idx]
    d,se = avg(delta),math.sqrt(var(delta)/len(idx))
    out = dict(delta=d,se=se,upper=d+3*se,lower=d-3*se,
        win=sum(x<0 for x in delta),loss=sum(x>0 for x in delta),tie=delta.count(0),
        best=min(delta),worst=max(delta),best_b=idx[delta.index(min(delta))],worst_b=idx[delta.index(max(delta))],
        rmse_pct=100*(j["rmse"]/h["rmse"]-1) if h["rmse"] else None,
        independent_pct=100*(j["ind_rmse"]/h["ind_rmse"]-1) if j["ind_rmse"] and h["ind_rmse"] else None)
    for k in j:
        if k not in ("ind_rmse","opposite"):
            out["diff_"+k] = j[k]-h[k]
    return out


def rebuild(folder,banks,B,chunk,q):
    observed = {k:v for k,v in banks.items() if v["verdict"]!="incomplete"}
    results = {k:"incomplete" for k in banks if k not in observed}
    if not observed:
        return dict(verdicts=results,comparisons=0,max_abs=0.)
    specs = dict(summary="bank method",repeat="bank method b",comparison="bank method",
                 decomposition="bank method",leave_one="bank method omit")
    tables = {k:index(folder,k,v) for k,v in specs.items()}
    for k,n in dict(summary=5,repeat=B*5,comparison=4,decomposition=5,leave_one=B//chunk*5).items():
        check(len(tables[k])==len(observed)*n,"size "+k)
    checks = []
    ratios = []
    def match(row,**expected):
        for k,y in expected.items():
            x = row[k]
            if isinstance(y,str):
                check(x==y,k)
            elif y is None:
                check(x=="",k)
            else:
                err = abs(float(x)-y)
                if k in ("rmse_pct","independent_pct"):
                    ratios.append(err)
                    check(err<1e-8,k)
                else:
                    checks.append(err)
                    check(err<=1e-11,f"{k} {x} vs {y}")
    for bank,info in observed.items():
        target = info["target"]
        errors = {}
        sampling = []
        for k in METHODS:
            rows = [tables["repeat"][bank,k,b] for b in range(B)]
            errors[k] = []
            for b,r in enumerate(rows):
                z,l,h,s = (float(r[a]) for a in ("z","z_lo","z_hi","single_mse"))
                check(math.isfinite(s) and s+1e-12>=z*z,"single")
                match(r,q=q,n_lo=q//2,n_hi=q//2,z=(l+h)/2,score=target["target"]+z,
                      **{v:target[v] for v in ("target","target_lo","target_hi")})
                counts = tuple(int(r[a]) for a in ("distinct","repeated","floor","nonpositive"))
                if k==METHODS[0]:
                    sampling.append(counts)
                check(sampling[b]==counts and all(0<=x<=q for x in counts[2:]) and
                      0<=int(r["clip"])<=q,"counts")
                errors[k].append((z,l,h,s))
            match(tables["summary"][bank,k],score=avg([float(r["score"]) for r in rows]),
                target=target["target"],**{a:sum(int(r[a]) for r in rows) for a in ("clip","floor","nonpositive")})
        check(avg([v[0] for v in sampling])==info["distinct_mean"] and
              sum(v[1] for v in sampling)==info["repeat_count"],"sampling")
        for omit in range(-1,B//chunk):
            idx = [b for b in range(B) if b//chunk!=omit]
            parts = {}
            for k in METHODS:
                row = tables["decomposition"][bank,k] if omit<0 else tables["leave_one"][bank,k,omit]
                part = risk([errors[k][b] for b in idx],float(row["mean_query_bias_sq"]),q)
                parts[k] = part
                match(row,n=len(idx),**part)
            verdicts = []
            for k in METHODS[:-1]:
                row = tables["comparison"][bank,k] if omit<0 else tables["leave_one"][bank,k,omit]
                result = comparison(parts["T_J"],parts[k],errors,idx,k)
                match(row,n=len(idx),**result)
                d,t = result["delta"],3*result["se"]
                verdicts.append(1 if d < -t else -1 if d>t else 0)
            verdict = "stop" if -1 in verdicts else "retain" if min(verdicts)==1 else "insufficient"
            if omit==-1:
                results[bank] = verdict
                check(verdict==info["verdict"],"full verdict")
                for k,r in parts.items():
                    match(tables["summary"][bank,k],n=B,verdict=verdict,bias=r["bias"],mse=r["R_shared"],
                          rmse=r["rmse"],single_mse=r["single_mse"],single_rmse=math.sqrt(r["single_mse"]))
                    if k!="T_J":
                        match(tables["comparison"][bank,k],verdict=verdict)
            else:
                check(verdict==info["leave"][omit],"omit")
                for k in METHODS:
                    match(tables["leave_one"][bank,k,omit],verdict=verdict)
    return dict(verdicts=results,comparisons=len(checks)+len(ratios),max_abs=max(checks),max_pct=max(ratios,default=0.))


def verify(folder):
    def digest(x):
        return hashlib.sha256((json.dumps(x,indent=2,sort_keys=True)+"\n").encode()).hexdigest()
    c = json.loads((folder/"checks.json").read_bytes())
    lock = c["frozen"]
    check(digest(lock)==c["lock_sha256"] and digest(c["tests"])==lock["tests_sha256"],"lock")
    for k,v in c["banks"].items():
        if v["verdict"]!="incomplete":
            check(v["inputs"]["lock"]==c["lock_sha256"] and v["inputs"]["files"]==lock["inputs"][k]
                  and v["inputs"]["stamp"]==lock["stamps"][k] and digest(v["inputs"])==v["sealed"]["inputs"]
                  and digest({a:b for a,b in v.items() if a not in ("decision_sha256","timing","inputs")})
                  ==v["decision_sha256"],"receipt")
    check(set(c["csv_sha256"])=={p.name for p in folder.glob("*.csv")},"inventory")
    for name,pin in c["csv_sha256"].items():
        check(hashlib.sha256((folder/name).read_bytes()).hexdigest()==pin,name)
    result = rebuild(folder,c["banks"],2048,32,2000)
    check(result["verdicts"]==c["public"]["verdicts"] and result["comparisons"]==c["public"]["comparisons"],"decision")
    return result


if __name__=="__main__":
    print(verify(ROOT))
