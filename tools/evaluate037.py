"""只读已封存评分和参考。先按块累积均值，再计算每个单元的配对风险。"""
import csv
import time
import tracemalloc
import numpy as np
from freeze037 import (ROOT,OUT,CONFIG,BANKS,B,Q,CHUNK,UNITS,check,digest,frozen,get_plan,
                       read,save,seal,structure,unpack)
from predict037 import binding,load_seal,chunks
from metrics037 import analyze,ranks,RULES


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
    nu = len(UNITS[bank])
    gains = []
    n = nu*len(cb["attrs"])
    for v,mi,h,ri in blocks():
        for j,meta in enumerate(mi):
            b = meta["b"]
            mask,t = unpack(rows[b],M)
            check(meta["counts"]==structure(mask,t,R) and b==ri[j]["b"],"structure")
            if b in (0,B-1):
                audits.extend([s["audit"] for s in meta["items"]]+[ri[j]["audit"]])
            for i,(cfg,(m,r)) in enumerate(CONFIG.items()):
                item = meta["items"][i]
                us,hs,cal = item["stats"],ri[j]["stats"],item["calibration"]
                gains.append(dict(bank=bank,config=cfg,m=m,r=r,b=b,floor_count=us["floor"],
                                  equal=us["equal"],nonpos=us["nonpos"],**cal))
                for k in range(n):
                    scores = dict(zip(RULES,v[j,i,:,k],strict=True))
                    counts = {tag:us[tag][k] for tag in us if tag.endswith("clip")}
                    out.append(dict(bank=bank,attr=cb["attrs"][k//nu],unit=UNITS[bank][k%nu],
                        config=cfg,m=m,r=r,reads=m*r,b=b,**scores,H=h[j,k].mean(),
                        floor_count=us["floor"],equal=us["equal"],nonpos=us["nonpos"],**counts,
                        h_floor=hs["floor"],h_equal=hs["equal"],h_nonpos=hs["nonpos"],h_clip=hs["clip"][k],
                        fallback=cal["fallback"],cal_fallback=cal["cal_fallback"]))
    check(len(audits)==14 and all(z["stats"]<=1e-11 and z["integrated"]<=1e-9 for z in audits),"audit")
    return out,gains,dict(endpoint=audits,inputs=read(bank+".json"))


def run(folder):
    lock = frozen()
    ca,ref = [load_seal(stage,lock) for stage in ("candidate","reference")]
    folder.mkdir(parents=True,exist_ok=False)
    start,cpu = time.perf_counter(),time.process_time()
    tracemalloc.start()
    tables = {k:[] for k in ("summary","comparison","replica","did","leave_one","bias","mae")}
    def export(name,data):
        if data:
            with (folder/(name+".csv")).open("x",encoding="utf8",newline="") as stream:
                writer = csv.DictWriter(stream,fieldnames=list(data[0]),lineterminator="\n")
                writer.writeheader()
                writer.writerows(data)
    results,audits,failed,gains = {},{},{},[]
    forecast = read("forecast.json")
    errors = (OSError,KeyError,ValueError,AssertionError,IndexError,FloatingPointError)
    for bank in BANKS:
        try:
            records,shared,receipt = extract(bank,lock,ca,ref)
        except errors as exc:
            failed[bank] = type(exc).__name__
            print(bank,"incomplete",exc)
            continue
        audits[bank] = receipt
        for a in CONFIG:
            export("repeat_"+bank+"_"+a,[r for r in records if r["config"]==a])
        gains.extend(shared)
        for attr in receipt["inputs"]["attrs"]:
            try:
                parts,result = analyze(bank,attr,[r for r in records if r["attr"]==attr],forecast)
                for dst,src in parts.items():
                    tables[dst].extend(src)
                if result:
                    results["primary"] = result
            except errors as exc:
                failed[bank+"_"+attr] = type(exc).__name__
                print(bank,attr,"incomplete",exc)
        del records
    results.setdefault("primary",dict(decision="incomplete"))
    if len(tables["mae"])==10:
        combined = {}
        for model in ("L","N","D","S","zero"):
            v = [x["mae_pp"] for x in tables["mae"] if x["model"]==model]
            combined[model] = np.mean(v) if "NA" not in v else "NA"
        tables["mae"].extend(ranks("equal",combined))
    for name,data in tables.items():
        export(name,data)
    export("gains",gains)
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
    first,second = OUT/"public",ROOT/"runs/rebuild037/public"
    run(first)
    run(second)
    check({p.name:digest(p) for p in first.iterdir()}=={p.name:digest(p) for p in second.iterdir()}
          and all(p.read_bytes()==(second/p.name).read_bytes() for p in first.iterdir()),"exports")
    print("byte match")
