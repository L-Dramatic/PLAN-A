"""只在评分完整封存并核读后计算 z 和 s，双导出复用同一计时收据。"""
import csv
import time
import tracemalloc
from itertools import combinations
import numpy as np
from freeze031 import (OUT,ROOT,BANKS,SIZE,CONFIG,Q,B,check,digest,frozen,get_plan,
                       read,save,seal)
from history031 import diagnose
from predict031 import ARMS,binding,collect,coefficient,counts
from metrics031 import analyze


def repeat(bank,c,bind,scores,items,tau,rows,writer):
    R = SIZE[bank][0]
    m,r = CONFIG[c]
    attrs = bind["attrs"]
    pairs = list(combinations(attrs,2))
    out,audits = {},[]
    for j,arm in enumerate(ARMS):
        meta = [x["arms"][j] for x in items]
        offset = 251+1500*int(c=="B")+500*min(j,2)
        for b,t in enumerate(meta):
            u = rows[b,offset:offset+500].reshape(m,r)
            check(all(t[k]==v for k,v in counts(rows[b,1:m+1],u).items()),"counts")
            if t["audit"]:
                audits.extend(t["audit"])
        d = np.array([x["D"] for x in meta])
        errors = {i:scores[:,j,k]-tau[i] for k,i in enumerate(attrs)}
        group = out[c,arm] = {}
        for i in attrs+[a+"-"+b for a,b in pairs]:
            if i in attrs:
                idx = attrs.index(i)
                y,e = tau[i],errors[i]
                avg = scores[:,j,idx].mean(1)
            else:
                f,g = i.split("-")
                e = errors[f]-errors[g]
                y = tau[f]-tau[g]
                avg = (scores[:,j,attrs.index(f)]-scores[:,j,attrs.index(g)]).mean(1)
            z,s = e.mean(1),(e*e).mean(1)
            check(np.max(abs(avg-y.mean()-z))<1e-12 and np.isfinite(s).all(),"mean")
            group[i] = dict(z=z,s=s,D=d)
            for b,t in enumerate(meta):
                writer.writerow([bank,c,arm,i,b,m,r,R,coefficient(r,R,arm),avg[b],float(y.mean()),z[b],s[b],
                                 t["D"],t["duplicate"],t["distinct"],t["repeated"],t["floor"],t["nonpos"],
                                 t["clip"][idx] if i in attrs else "NA"])
    return out,dict(n=len(audits)*Q,max_abs=max(audits))


def run(folder):
    lock = frozen()
    pin = read("sealed.json")
    check(not pin["failed"] and pin["pin"]==read("forecast.sha256.json"),"incomplete")
    fc = read("forecast.json")
    check(seal(fc)==pin["pin"]["forecast"] and fc["lock"]==seal(lock),"forecast")
    check(not folder.exists(),"output")
    folder.mkdir(parents=True)
    start,cpu = time.perf_counter(),time.process_time()
    tracemalloc.start()
    summary,comparison,leave = [],[],[]
    results,audits,receipts = {},{},{}
    with (folder/"repeat.csv").open("x",encoding="utf8",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow("bank config arm scope b m r R c score target z s D duplicate distinct repeated floor nonpos clip".split())
        for bank in BANKS:
            bind = binding(lock,bank)
            rows = get_plan(bank)
            receipts[bank] = read(bank+".json")
            arrays = {}
            ref = fc["banks"][bank]
            path = OUT/(bank+"_target.npz")
            check(digest(path)==ref["target_sha256"],"target")
            with np.load(path,allow_pickle=False) as tau:
                for c in CONFIG:
                    receipt,items,v = collect(bind,c,rows)
                    check(receipt==pin["done"][bank][c],"block seal")
                    data,audits[bank+"_"+c] = repeat(bank,c,bind,v,items,tau,rows,w)
                    arrays.update(data)
                    del v
            s,x,l,results[bank] = analyze(bank,arrays,ref)
            summary.extend(s)
            comparison.extend(x)
            leave.extend(l)
    for name,data in (("summary",summary),("comparison",comparison),("leave_one",leave)):
        with (folder/(name+".csv")).open("x",encoding="utf8",newline="") as f:
            w = csv.DictWriter(f,fieldnames=list(data[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(data)
    save(folder/"history.json",diagnose())
    save(folder/"forecast.json",fc)
    if not (OUT/"evaluation.json").exists():
        save(OUT/"evaluation.json",dict(cpu=time.process_time()-cpu,seconds=time.perf_counter()-start,
             peak_bytes=tracemalloc.get_traced_memory()[1]))
    tracemalloc.stop()
    checks = dict(frozen=lock,lock_sha256=seal(lock),tests=read("tests.json"),inputs=receipts,
                  score_seal=pin,score_sha256=seal(pin),scoring=read("memory.json"),
                  evaluation=read("evaluation.json"),audits=audits,results=results,
                  files={f.name:digest(f) for f in folder.iterdir()})
    save(folder/"checks.json",checks)
    print(folder.parent.name,seal(checks),[(k,v["verdict"]) for k,v in results.items()])


if __name__=="__main__":
    first,second = OUT/"public",ROOT/"runs/rebuild031/public"
    run(first)
    run(second)
    check({p.name:digest(p) for p in first.iterdir()}=={p.name:digest(p) for p in second.iterdir()}
          and all(p.read_bytes()==(second/p.name).read_bytes() for p in first.iterdir()),"exports")
    print("byte match")
