"""只读复核 028–030 有放回计划、旧表与事后线性诊断。"""
import csv
import json
from itertools import combinations
import numpy as np
import freeze028, freeze029, freeze030
from freeze030 import ROOT,check


def diagnose():
    out = {}
    for mod in (freeze028,freeze029,freeze030):
        folder = ROOT/"reports"/mod.__name__[-3:]
        plan = mod.plan()
        check(mod.sha(plan)==mod.PIN,"old plan")
        u = plan[:,251:1501].reshape(-1,250,5)
        with (folder/"repeat.csv").open(encoding="utf8",newline="") as f:
            rows = {(x["config"],x.get("attr",x.get("scope")),int(x["b"])):x for x in csv.DictReader(f)}
        entry = dict(plan=mod.PIN)
        for c in ("A","B"):
            m,r = mod.CONFIG[c]
            v = u[:,:m,:r]
            du = (np.diff(np.sort(v,axis=2),axis=2)==0)
            D = sum((v[:,:,j]==v[:,:,k]).sum(1) for j,k in combinations(range(r),2))
            distinct = [len(set(a)) for a in plan[:,1:m+1]]
            keys = [key for config,key,b in rows if config==c and b==0]
            z = {}
            for key in keys:
                xs = [rows[c,key,b] for b in range(len(D))]
                for name,seq in dict(distinct=distinct,duplicate=du.sum((1,2)),repeated=du.any(2).sum(1)).items():
                    check(np.array_equal([int(x[name]) for x in xs],seq),name)
                z[key] = np.array([float(x["z"]) for x in xs])
            pairs = [z[i]-z[j] for i,j in combinations(mod.ATTR,2)]
            t = D-D.mean()
            def fit(x):
                return (x@t)/(t@t)*t
            p = z["P"]
            corr = np.corrcoef(D,p)[0,1]
            y = p-fit(p)
            entry[c] = dict(corr=float(corr),explained=float(corr**2),
                pooled=float(sum(fit(x).var() for x in pairs)/sum(x.var() for x in pairs)),
                D=float(D.mean()),var=float(p.var()),after=float(y.var()),mse=float(np.mean(y*y)),
                original=float(np.mean(p*p)),slope=float((p@t)/(t@t)))
        entry["diff"] = {k:entry["A"][k]-entry["B"][k] for k in ("var","after","mse","original")}
        if mod is freeze030:
            old = json.loads((folder/"forecast.json").read_bytes())
            delta = old["coeff"]["P"]["risks"]["2000"]["p"]
            e = entry["diff"]
            entry["gap"] = dict(p=delta,bias2=e["original"]-e["var"],
                                ratio=(e["original"]-e["var"])/(e["original"]-delta))
        out[folder.name] = entry
    return out


if __name__=="__main__":
    print(json.dumps(diagnose(),indent=2,allow_nan=False))
