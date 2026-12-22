"""配对后独立导出两次，只读冻结的组分。"""
import csv
import time
import itertools
import numpy as np
from freeze042 import OUT,CFG,check,seal,confirm,read,digest,frozen
from run042 import replay,phase
from metrics042 import tables,decisions
from figure042 import draw

def aggregates(x,h,sl):
    z={}
    for panel,pre in ((x,""),(h,"H_")):
        d={k:np.asarray(v)[sl] for k,v in panel.items()}
        check(all(a.shape==d["Orig"].shape and np.isfinite(a).all() for a in d.values()),"finite groups")
        for n,v in d.items():
            if n in ("Orig","Plug"):
                z["H" if pre else n]=v.mean()
            elif n in ("s","p","theta","W"):
                z[pre+n]=v.mean()
            else:
                z[pre+n]=int(v.sum())
    for rule in ("Orig","Plug"):
        e=np.asarray(x[rule])[sl]-np.asarray(h["Orig"])[sl]
        z["err_"+rule]=e.mean()
        z["loss_"+rule]=(e**2).mean()
        z["abs_"+rule]=abs(e).mean()
        z["max_abs_"+rule]=abs(e).max()
    return z

def pair(lock):
    data=[]
    audit=[]
    for ca,ref in zip(phase(lock,"candidate"),phase(lock,"reference"),strict=True):
        for x,y in zip(ca,ref,strict=True):
            check((x["b"],x["plan"])==(y["b"],y["plan"]),"pair")
            b=x["b"]
            h=y["scores"]["H"]
            for key,item in itertools.chain(x["scores"].items(),y["scores"].items()):
                check(all(len(v)==65 for v in item["groups"].values()),"65 scores")
                check(set(item["audit"])==({"64","2000"} if b in (0,511) else set()),"endpoint")
                for k,errors in item["audit"].items():
                    audit.append(dict(b=b,config=key,k=int(k),**errors))
            for m,r in CFG:
                for k,sl in [(64,slice(64)),(2000,slice(64,65))]:
                    means=aggregates(x["scores"][f"{m}x{r}"]["groups"],h["groups"],sl)
                    data.append(dict(b=b,m=m,r=r,k=k,groups=64 if k==64 else 1,**means))
    check(len(data)==4096 and len(audit)==20 and sum(t["groups"] for t in data)==133120,"pair count")
    return data,audit

def export(folder,lock):
    folder.mkdir(exist_ok=True)
    old=replay(lock)
    data,audit=pair(lock)
    t=tables(data,lock["predictions"])
    t.update(repeat=data,replay=old,audit=audit)
    for name,rows in t.items():
        with (folder/(name+".csv")).open("w",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    draw(t["summary"],folder/"intervals.svg")
    return {p.name:digest(p) for p in folder.iterdir() if p.suffix in (".csv",".svg")},t

if __name__=="__main__":
    start=time.time_ns()
    lock=frozen()
    hashes,t=export(OUT/"public",lock)
    copy,_=export(OUT/"rebuild",lock)
    check(copy==hashes,"rebuild")
    failures=[p.stem for p in OUT.glob("failure_*.json")]
    checks=dict(lock=seal(lock),frozen=lock,input_checks=read("inputs"),known=read("replay"),
                candidate=read("candidate"),reference=read("reference"),
                time_ns={n:read(n+"_time") for n in ("replay","candidate","reference")},
                order=["041","appendix A/B","synthetic","seal and verify","inputs","replay pass",
                       "candidate seal and verify","reference seal and verify","pair and export twice"],
                timing_export=[start,time.time_ns()],rows={k:len(v) for k,v in t.items()},
                max_author=max(a["author"] for a in t["audit"]),
                max_plug=max(a["plug"] for a in t["audit"] if a["config"]!="H"),
                groups=dict(candidate=133120,reference=33280,reference_keys=1024),
                files=hashes,rebuild_identical=True,decisions=decisions(t),failures=failures,missing=[])
    confirm(OUT/"public/checks.json",checks)
    print(checks["decisions"],checks["max_author"],checks["max_plug"],len(hashes))
