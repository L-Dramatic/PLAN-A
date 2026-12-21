"""只读已封存评分和参考。先按块累积均值，再计算每个单元的风险及错配。"""
import csv
import time
import tracemalloc
import numpy as np
from freeze035 import (ROOT,OUT,CONFIG,BANKS,B,Q,CHUNK,UNITS,check,digest,frozen,get_plan,
                       read,save,seal,structure,unpack)
from predict035 import binding,load_seal,chunks
from metrics035 import terms,integrated,full,analyze,gaps


def verify(bank,lock,ca,ref):
    cb = binding(bank,lock)
    check(cb==ca["done"][bank]["binding"],"candidate binding")
    rb = dict(**cb,candidate=seal(ca))
    check(rb==ref["done"][bank]["binding"],"reference binding")
    return cb,rb


def extract(bank,lock,ca,ref):
    cb,rb = verify(bank,lock,ca,ref)
    rows,_ = get_plan(bank)
    R,M,q = cb["dimensions"]
    def blocks():
        a = chunks("candidate",cb,rows)
        b = chunks("reference",rb,rows)
        for j,((v,mi,ch),(h,ri,rh)) in enumerate(zip(a,b,strict=True)):
            check(ch==ca["done"][bank]["blocks"][j] and rh==ref["done"][bank]["blocks"][j],"receipt")
            yield v,mi,h,ri
    out,audits,err = [],[],0.
    n = 4*len(cb["attrs"])
    for v,mi,h,ri in blocks():
        for j,meta in enumerate(mi):
            b = meta["b"]
            mask,t = unpack(rows[b],M)
            check(meta["counts"]==structure(mask,t,R) and b==ri[j]["b"],"structure")
            if b in (0,B-1):
                audits.extend([s["audit"] for s in meta["items"]]+[ri[j]["audit"]])
        for i,a in enumerate(CONFIG):
            u,k19 = v[:,i,:n],v[:,i,n:2*n]
            f = np.broadcast_to(v[:,i,-1:],u.shape)
            check(((f==0)|(f==1)).all(),"indicator")
            t,y,z = (x.mean(-1) for x in (u,h,k19))
            direct = full(t,f.mean(-1),z)
            for key,l in integrated(terms(Q,u,f,k19,h)).items():
                err = max(err,float(np.max(abs(l-(direct[key]-y)**2))))
            small = terms(500,u,f,k19,h)
            for j,meta in enumerate(mi):
                us,ks = meta["items"][i]["stats"]
                hs = ri[j]["stats"]
                check(us["floor"]==f[j,0].sum() and ks["floor"]>=us["floor"]
                      and us["nonpos"]==ks["nonpos"],"floor count")
                for r in range(n):
                    row = dict(bank=bank,attr=cb["attrs"][r//4],config=a,m=CONFIG[a][0],r=CONFIG[a][1],
                               reads=CONFIG[a][0]*CONFIG[a][1],unit=UNITS[r%4],
                               b=meta["b"],t=t[j,r],h=y[j,r],floor_count=us["floor"],
                               nonpos=us["nonpos"],clip=us["clip"][r],k19=z[j,r],
                               k_floor=ks["floor"],k_clip=ks["clip"][r],h_floor=hs["floor"],
                               h_nonpos=hs["nonpos"],h_clip=hs["clip"][r])
                    row.update({k:x[j,r] for k,x in small.items()})
                    out.append(row)
    check(len(audits)==2*(1+len(CONFIG)) and max(audits)<=1e-11 and err<1e-13,"audit")
    return out,dict(endpoint=audits,moment_error=err,inputs=read(bank+".json"))


def run(folder):
    lock = frozen()
    ca,ref = [load_seal(stage,lock) for stage in ("candidate","reference")]
    folder.mkdir(parents=True,exist_ok=False)
    start,cpu = time.perf_counter(),time.process_time()
    tracemalloc.start()
    tables = {k:[] for k in ("summary","comparison","leave_one","mechanism")}
    def export(name,data):
        if data:
            with (folder/(name+".csv")).open("x",encoding="utf8",newline="") as stream:
                writer = csv.DictWriter(stream,fieldnames=list(data[0]),lineterminator="\n")
                writer.writeheader()
                writer.writerows(data)
    results,audits,failed,all_gaps = {},{},{},[]
    errors = (OSError,KeyError,ValueError,AssertionError,IndexError,FloatingPointError)
    for bank in BANKS:
        try:
            records,receipt = extract(bank,lock,ca,ref)
        except errors as exc:
            failed[bank] = type(exc).__name__
            print(bank,"incomplete",exc)
            continue
        audits[bank] = receipt
        for a in CONFIG:
            export("repeat_"+bank+"_"+a,[r for r in records if r["config"]==a])
        by_method = {}
        receipt["budget_error"] = {}
        for attr in receipt["inputs"]["attrs"]:
            try:
                parts,result,data,err = analyze(bank,attr,[r for r in records if r["attr"]==attr])
                receipt["budget_error"][attr] = err
                by_method[attr] = data
                for dst,src in zip(tables.values(),parts,strict=True):
                    dst.extend(src)
                if result:
                    results["primary"] = result
            except errors as exc:
                failed[bank+"_"+attr] = type(exc).__name__
                print(bank,attr,"incomplete",exc)
        del records
        try:
            all_gaps.extend(gaps(bank,by_method))
        except errors as exc:
            failed[bank+"_gaps"] = type(exc).__name__
            print(bank,"gaps incomplete",exc)
    results.setdefault("primary",dict(verdict="incomplete"))
    for name,data in dict(**tables,gaps=all_gaps).items():
        export(name,data)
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
    print(folder.parent.name,seal(checks),results,failed)


if __name__=="__main__":
    first,second = OUT/"public",ROOT/"runs/rebuild035/public"
    run(first)
    run(second)
    check({p.name:digest(p) for p in first.iterdir()}=={p.name:digest(p) for p in second.iterdir()}
          and all(p.read_bytes()==(second/p.name).read_bytes() for p in first.iterdir()),"exports")
    print("byte match")
