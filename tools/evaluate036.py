"""只读已封存评分和参考。先按块累积均值，再计算每个单元的风险及错配。"""
import csv
import time
import tracemalloc
import numpy as np
from freeze036 import (ROOT,OUT,CONFIG,BANKS,B,Q,CHUNK,UNITS,check,digest,frozen,get_plan,
                       read,save,seal,structure,unpack)
from predict036 import binding,load_seal,chunks
from metrics036 import analyze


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
    out,audits = [],[]
    n = 4*len(cb["attrs"])
    for v,mi,h,ri in blocks():
        for j,meta in enumerate(mi):
            b = meta["b"]
            mask,t = unpack(rows[b],M)
            check(meta["counts"]==structure(mask,t,R) and b==ri[j]["b"],"structure")
            if b in (0,B-1):
                audits.extend([s["audit"] for s in meta["items"]]+[ri[j]["audit"]])
            for i,(cfg,(m,r)) in enumerate(CONFIG.items()):
                item = meta["items"][i]
                us,ks,*extra = item["stats"]
                hs = ri[j]["stats"]
                cal = item["calibration"]
                check((cfg=="40x2")==bool(extra) and ks["floor"]>=us["floor"]
                      and ks["nonpos"]==us["nonpos"],"counts")
                if extra:
                    check(extra[0]["nonpos"]==us["nonpos"] and extra[0]["floor"]<=us["floor"],"control")
                for k in range(n):
                    u,c,step,p99,k19,wide,gcal = v[j,i,:,k]
                    f = us["floor"]/Q
                    check(c==(1-.1*f)*u and p99==.99*u and step==(p99 if f>=.05 else u),"candidate")
                    out.append(dict(bank=bank,attr=cb["attrs"][k//4],config=cfg,m=m,r=r,reads=m*r,
                        unit=UNITS[k%4],b=b,t=u,h=h[j,k].mean(),floor_count=us["floor"],
                        nonpos=us["nonpos"],clip=us["clip"][k],U=u,C=c,Step=step,P99=p99,K19=k19,
                        k19_floor=ks["floor"],k19_clip=ks["clip"][k],K225=wide if extra else "NA",
                        k225_floor=extra[0]["floor"] if extra else "NA",
                        k225_clip=extra[0]["clip"][k] if extra else "NA",
                        h_floor=hs["floor"],h_nonpos=hs["nonpos"],h_clip=hs["clip"][k],
                        c=cal["c"],G=cal["G"],fallback=cal["fallback"],GCal=gcal,
                        mean_clip=cal["mean_clip"][k]))
    check(len(audits)==14 and max(audits)<=1e-11,"audit")
    return out,dict(endpoint=audits,inputs=read(bank+".json"))


def run(folder):
    lock = frozen()
    ca,ref = [load_seal(stage,lock) for stage in ("candidate","reference")]
    folder.mkdir(parents=True,exist_ok=False)
    start,cpu = time.perf_counter(),time.process_time()
    tracemalloc.start()
    tables = {k:[] for k in ("summary","comparison","direction","leave_one","mae")}
    def export(name,data):
        if data:
            with (folder/(name+".csv")).open("x",encoding="utf8",newline="") as stream:
                writer = csv.DictWriter(stream,fieldnames=list(data[0]),lineterminator="\n")
                writer.writeheader()
                writer.writerows(data)
    results,audits,failed,gains = {},{},{},{}
    forecast = read("forecast.json")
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
        for row in records:
            key = row["m"],row["r"],row["floor_count"]
            val = {k:row[k] for k in ("m","r","floor_count","c","G","fallback")}
            check(gains.setdefault(key,val)==val,"lookup")
        for attr in receipt["inputs"]["attrs"]:
            try:
                parts,result = analyze(bank,attr,[r for r in records if r["attr"]==attr],forecast)
                for dst,src in zip(tables.values(),parts,strict=True):
                    dst.extend(src)
                if result:
                    results["primary"] = result
            except errors as exc:
                failed[bank+"_"+attr] = type(exc).__name__
                print(bank,attr,"incomplete",exc)
        del records
    results.setdefault("primary",dict(verdict="incomplete"))
    for name,data in tables.items():
        export(name,data)
    export("gains",[gains[k] for k in sorted(gains)])
    for file in ("forecast.json","theory.json"):
        (folder/file).write_bytes((OUT/file).read_bytes())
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
    first,second = OUT/"public",ROOT/"runs/rebuild036/public"
    run(first)
    run(second)
    check({p.name:digest(p) for p in first.iterdir()}=={p.name:digest(p) for p in second.iterdir()}
          and all(p.read_bytes()==(second/p.name).read_bytes() for p in first.iterdir()),"exports")
    print("byte match")
