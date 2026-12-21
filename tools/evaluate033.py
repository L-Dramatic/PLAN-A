"""只读已封存评分和参考。先按块累积均值，再计算每个单元的风险及错配。"""
import csv
import time
import tracemalloc
import numpy as np
from freeze033 import (ROOT,OUT,BANKS,B,Q,CHUNK,UNITS,check,digest,frozen,get_plan,
                       read,save,seal,structure,unpack)
from predict033 import binding,load_seal,chunks
from metrics033 import inner,off_terms,analyze


def verify(bank,lock,ca,ref):
    cb = binding(bank,lock)
    check(cb==ca["done"][bank]["binding"],"candidate binding")
    info = read(bank+"_global.json")
    path = OUT/(bank+"_global.npy")
    rb = dict(**cb,candidate=seal(ca))
    check(info["bind"]==rb and info["digest"]==digest(path),"global")
    rb.update(global_sha=seal(info))
    check(rb==ref["done"][bank]["binding"],"reference binding")
    return cb,rb,info,np.load(path,allow_pickle=False)


def extract(bank,lock,ca,ref):
    cb,rb,info,(g,tau) = verify(bank,lock,ca,ref)
    rows,_ = get_plan(bank)
    R,M,q = cb["dimensions"]
    def blocks():
        a = chunks("candidate",cb,rows)
        b = chunks("reference",rb,rows)
        for j,((v,mi,ch),(h,ri,rh)) in enumerate(zip(a,b,strict=True)):
            check(ch==ca["done"][bank]["blocks"][j] and rh==ref["done"][bank]["blocks"][j],"receipt")
            yield v,mi,h,ri
    mean_k,mean_h = np.zeros_like(g),np.zeros_like(g)
    for v,_,h,_ in blocks():
        mean_k += (v[:,0,0]-v[:,1,0]).sum(0)/B
        mean_h += h.sum(0)/B
    out,audits,fallback = [],[],[]
    for v,mi,h,ri in blocks():
        u = (v[:,0,0],v[:,1,0])
        off,center = off_terms(u,h,mean_k,mean_h,B,500)
        hg = inner(u[0]-u[1],g-h,500)
        gt = inner(u[0]-u[1],tau-g,500)
        for j,meta in enumerate(mi):
            b = meta["b"]
            mask,t = unpack(rows[b],M)
            check(meta["counts"]==structure(mask,t,R) and b==ri[j]["b"],"structure")
            if b in (0,B-1):
                audits.extend([s["audit"] for s in meta["items"]]+[ri[j]["audit"]])
            if ri[j]["fallback"]:
                fallback.append(dict(b=b,error=ri[j]["fallback"]))
            for i,unit in enumerate(UNITS):
                row = dict(bank=bank,b=b,unit=unit)
                row.update(zip(("A_reads","B_reads","AB","union","H_reads","AH","BH"),meta["counts"]))
                def add(key,x,stats):
                    row.update({key:float(x.mean()),key+"_floor":stats["floor"],
                                key+"_nonpos":stats["nonpos"],key+"_clip":stats["clip"][i]})
                add("H",h[j,i],ri[j]["stats"])
                add("G",g[i],info["stats"])
                row["tau"] = float(tau[i].mean())
                for ci,c in enumerate("AB"):
                    for fi,method in enumerate("UF"):
                        x = v[j,ci,fi,i]
                        add(method+c,x,meta["items"][ci]["stats"][fi])
                        targets = [("H",h[j,i]),("G",g[i]),("t",tau[i])] if fi==0 else [("t",tau[i])]
                        for suffix,y in targets:
                            e = x-y
                            prefix = method+suffix+"_"+c
                            row[prefix+"_z"] = float(e.mean())
                            row[prefix+"_s"] = float(np.mean(e*e))
                row.update(d_off=float(off[j,i]),center_ip=float(center[j,i]),
                           HG_ip=float(hg[j,i]),Gt_ip=float(gt[j,i]))
                out.append(row)
    check(len(audits)==6 and max(audits)<=1e-11,"audit")
    return out,dict(endpoint=audits,global_info=info,fallback=fallback,inputs=read(bank+".json"))


def run(folder):
    lock = frozen()
    ca,ref = [load_seal(stage,lock) for stage in ("candidate","reference")]
    folder.mkdir(parents=True,exist_ok=False)
    start,cpu = time.perf_counter(),time.process_time()
    tracemalloc.start()
    tables = {k:[] for k in ("summary","comparison","leave_one")}
    repeats,results,audits,failed = [],{},{},{}
    for bank in BANKS:
        try:
            records,receipt = extract(bank,lock,ca,ref)
            parts,result = analyze(bank,records)
            for dst,src in zip(tables.values(),parts,strict=True):
                dst.extend(src)
            results[bank],audits[bank] = result,receipt
            repeats.extend(records)
        except (OSError,KeyError,ValueError,AssertionError,IndexError,FloatingPointError) as exc:
            failed[bank] = type(exc).__name__
            print(bank,"incomplete",exc)
    for name,data in dict(**tables,repeat=repeats).items():
        if data:
            with (folder/(name+".csv")).open("x",encoding="utf8",newline="") as f:
                w = csv.DictWriter(f,fieldnames=list(data[0]),lineterminator="\n")
                w.writeheader()
                w.writerows(data)
    (folder/"history.txt").write_bytes((OUT/"history.txt").read_bytes())
    if not (OUT/"evaluation.json").exists():
        save(OUT/"evaluation.json",dict(cpu=time.process_time()-cpu,seconds=time.perf_counter()-start,
             peak_bytes=tracemalloc.get_traced_memory()[1]))
    tracemalloc.stop()
    checks = dict(frozen=lock,lock_sha256=seal(lock),tests=read("tests.json"),candidate=ca,reference=ref,
                  candidate_sha256=seal(ca),reference_sha256=seal(ref),failed=failed,
                  timing={k:read(k+".json") for k in ["evaluation"]+
                          [s+"_"+b+"_time" for s in ("candidate","reference") for b in BANKS]},
                  audits=audits,results=results,files={f.name:digest(f) for f in folder.iterdir()})
    save(folder/"checks.json",checks)
    print(folder.parent.name,seal(checks),[(k,v["gate"]["verdict"]) for k,v in results.items()])


if __name__=="__main__":
    first,second = OUT/"public",ROOT/"runs/rebuild033/public"
    run(first)
    run(second)
    check({p.name:digest(p) for p in first.iterdir()}=={p.name:digest(p) for p in second.iterdir()}
          and all(p.read_bytes()==(second/p.name).read_bytes() for p in first.iterdir()),"exports")
    print("byte match")
