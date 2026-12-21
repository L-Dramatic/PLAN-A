"""封存后分块回读。按单元计算再等权。"""
import csv
import time
import tracemalloc
import numpy as np
from freeze032 import (ROOT,OUT,BANKS,CONFIG,UNITS,B,Q,CHUNK,SIZE,check,digest,
                       frozen,groups,get_plan,read,save,seal)
from predict032 import ARMS,binding,block,counts,coefficient
from metrics032 import analyze,fixed,matrix,off
from history032 import diagnose


def extract(bank,c,bind,rows,tau,expected,mat,writer):
    R = SIZE[bank][0]
    m,r = CONFIG[c]
    buffer = {a:dict(z=[],s=[],fixed=[],total=np.zeros_like(tau)) for a in ARMS}
    hashes,seconds,errors = [],0.,[]
    panel_error,identity = 0.,0.
    for begin in range(0,B,CHUNK):
        scores,items,h,elapsed = block(OUT,bind,c,rows[begin:begin+CHUNK],B)
        hashes.append(h)
        seconds += elapsed
        for j,a in enumerate(ARMS):
            v = scores[:,j]
            e = v-tau
            z,s = e.mean(2),(e*e).mean(2)
            o = (e.sum(2)**2-(e*e).sum(2))/(Q*(Q-1))
            identity = max(identity,float(np.max(abs(o-off(z,s)))))
            part = buffer[a]
            part["z"].append(z)
            part["s"].append(s)
            part["total"] += e.sum(0)
            values = fixed(e,mat)
            part["fixed"].append(values)
            if begin in (0,B-CHUNK):
                idx = 0 if begin==0 else -1
                direct = [np.mean(e[idx][:,mask>0].mean(1)**2) for mask in mat]
                panel_error = max(panel_error,float(np.max(abs(direct-values[idx]))))
            offset = 251+1500*int(c=="B")+500*j
            av,target = v.mean(2),tau.mean(1)
            check(np.max(abs(av-target-z))<1e-12,"score")
            for ii,item in enumerate(items):
                b = item["b"]
                meta = item["arms"][j]
                errors.extend(meta["audit"])
                u = rows[b,offset:offset+500].reshape(m,r)
                check(all(meta[k]==val for k,val in counts(rows[b,1:m+1],u).items()),"multiplicity")
                for k,unit in enumerate(UNITS):
                    writer.writerow([bank,c,a,unit,b,m,r,R,coefficient(r,R,a),av[ii,k],target[k],
                        z[ii,k],s[ii,k],o[ii,k],meta["D"],meta["duplicate"],meta["distinct"],
                        meta["repeated"],meta["floor"],meta["nonpos"],meta["clip"][k]])
    check(expected==dict(digest=seal(hashes),seconds=seconds),"score seal")
    check(panel_error<1e-13 and identity<1e-14 and len(errors)==24,"audit")
    data = {a+c:dict(mu2=((v["total"]/B)**2).mean(1),
            **{k:np.concatenate(v[k]) for k in ("z","s","fixed")}) for a,v in buffer.items()}
    return data,dict(columns=len(errors)*Q,max_abs=max(errors),panels=panel_error,identity=identity)


def run(folder):
    lock = frozen()
    pin = read("sealed.json")
    check(not pin["failed"] and pin["pin"]==read("forecast.sha256.json"),"incomplete")
    fc = read("forecast.json")
    check(seal(fc)==pin["pin"]["forecast"] and fc["lock"]==seal(lock),"forecast")
    folder.mkdir(parents=True,exist_ok=False)
    start,cpu = time.perf_counter(),time.process_time()
    tracemalloc.start()
    tables = {k:[] for k in ("summary","comparison","leave_one","panels")}
    results,audits,receipts = {},{},{}
    with (folder/"repeat.csv").open("x",encoding="utf8",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow("bank config arm unit b m r R c score target z s o D duplicate distinct repeated floor nonpos clip".split())
        for bank in BANKS:
            bind = binding(lock,bank)
            rows = get_plan(bank)
            mat = matrix(groups(bank),Q)
            receipts[bank] = read(bank+".json")
            ref = fc["banks"][bank]
            path = OUT/(bank+"_target.npz")
            check(digest(path)==ref["target_sha256"],"target")
            with np.load(path,allow_pickle=False) as target:
                tau = np.stack([target[str(u)] for u in UNITS])
            arrays = {}
            for c in CONFIG:
                data,audits[bank+"_"+c] = extract(bank,c,bind,rows,tau,pin["done"][bank][c],mat,w)
                arrays.update(data)
            allrows,results[bank] = analyze(bank,arrays,ref)
            for dst,src in zip(tables.values(),allrows,strict=True):
                dst.extend(src)
    for name,data in tables.items():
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
    first,second = OUT/"public",ROOT/"runs/rebuild032/public"
    run(first)
    run(second)
    check({p.name:digest(p) for p in first.iterdir()}=={p.name:digest(p) for p in second.iterdir()}
          and all(p.read_bytes()==(second/p.name).read_bytes() for p in first.iterdir()),"exports")
    print("byte match")
