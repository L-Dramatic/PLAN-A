"""031 事后诊断，不将旧拟合或结论用于新评分。"""
import csv
import json
import numpy as np
from freeze032 import ROOT,B,check


def diagnose():
    with (ROOT/"reports/031/repeat.csv").open(encoding="utf8",newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["scope"]=="P"]
    d = {(r["bank"],r["config"],r["arm"],int(r["b"])):r for r in rows}
    check(len(d)==len(rows)==32768,"history")
    out = {}
    for bank in ("cifar10","qnli"):
        entry = out[bank] = {}
        delta,diag = {},{}
        for a in ("W","L","N","N0"):
            def get(key):
                return np.array([[float(d[bank,c,a,b][key]) for b in range(B)] for c in "AB"])
            z,s = get("z"),get("s")
            t,f = s[0]-s[1],z[0]**2-z[1]**2
            off = (2000*f-t)/1999
            v = (1-3/1999)*z*z+(3/1999)*s
            x = delta[a] = v[0]-v[1]
            diag[a] = t/500
            np.testing.assert_allclose(x,t/500+499*off/500,atol=1e-16,rtol=1e-12)
            root = 2000*(f.mean()-t.mean())/(2000*f.mean()-t.mean()) if t.mean()*f.mean()<0 else "none"
            entry[a] = dict(A=v[0].mean(),B=v[1].mean(),mean=x.mean(),se=x.std(ddof=1)/np.sqrt(B),
                            pct=100*(1-np.sqrt(v[0].mean()/v[1].mean())),root=root)
        j = delta["W"]-delta["L"]
        s = diag["W"]-diag["L"]
        entry["J"] = dict(mean=j.mean(),se=j.std(ddof=1)/np.sqrt(B),diagonal=s.mean(),cross=(j-s).mean(),
            NA_vs_LA=100*(1-np.sqrt(entry["N"]["A"]/entry["L"]["A"])))
    return out


if __name__=="__main__":
    print(json.dumps(diagnose(),indent=2))
