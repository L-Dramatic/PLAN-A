"""只读两道封存后的端点审计和均分，重建公开表。"""
import csv
import time
from freeze038 import (OUT,ROOT,CONFIG,BANKS,SIZE,B,CHUNK,check,confirm,seal,digest,
                       frozen,get_plan,read,unpack,structure)
from predict038 import chunks,receipt,binding
from metrics038 import analyze


def extract(bank,lock,ca,ref):
    cb=binding(bank,lock)
    rb=binding(bank,lock,seal(ca))
    check(ca["done"][bank]["binding"]==cb and ref["done"][bank]["binding"]==rb,"binding")
    plan,_=get_plan(bank)
    R,M=SIZE[bank]
    rows,refs,audits=[],[],[]
    for j,(a,h) in enumerate(zip(chunks("candidate",cb,plan),chunks("reference",rb,plan),strict=True)):
        check(a[1]==ca["done"][bank]["blocks"][j] and h[1]==ref["done"][bank]["blocks"][j],"block")
        for x,z in zip(a[0],h[0],strict=True):
            b=x["b"]
            check(z["b"]==b and x["counts"]==z["counts"]==structure(*unpack(plan[b],M),R),"physical")
            for i,attr in enumerate(cb["attrs"]):
                for u,unit in enumerate(cb["units"]):
                    key=dict(bank=bank,attr=attr,unit=unit,b=b)
                    k=2*i+u
                    hx=z["out"]["H"]["vals"][k]
                    base=dict(**key,H=hx["Orig"])
                    refs.append(dict(**base,**hx))
                    for name,(m,r) in CONFIG.items():
                        item=x["out"][name]["vals"][k]
                        rows.append(dict(**base,config=name,reads=m*r,theta_H=hx["theta"],**item))
                    if b in (0,B-1):
                        for tag,info in {**x["out"],**z["out"]}.items():
                            audits.append(dict(**key,config=tag,**info["audits"][k]))
    check(len(audits)==2*5*len(cb["attrs"])*2,"endpoints")
    return rows,refs,audits


def run(folder):
    lock=frozen()
    ca,ref=[receipt(k,lock) for k in ("candidate","reference")]
    start,cpu=time.perf_counter(),time.process_time()
    tables={k:[] for k in ("repeat","reference","endpoints","summary","comparison","replica",
                            "components","leave_one","cross","did","pooled","constants")}
    failed={}
    main=None
    inputs={}
    for bank in BANKS:
        try:
            rows,refs,tests=extract(bank,lock,ca,ref)
        except (KeyError,ValueError,AssertionError,OSError) as exc:
            failed[bank]=type(exc).__name__
            print(bank,exc)
            continue
        tables["repeat"].extend(rows)
        tables["reference"].extend(refs)
        tables["endpoints"].extend(tests)
        inputs[bank]=read(bank+".json")
        for attr in inputs[bank]["attrs"]:
            v=analyze(bank,attr,[t for t in rows if t["attr"]==attr],
                      [t for t in refs if t["attr"]==attr],tables)
            if v:
                main=v
    folder.mkdir(exist_ok=False,parents=True)
    for name,rows in tables.items():
        if rows:
            with (folder/(name+".csv")).open("x",encoding="utf8",newline="") as fp:
                w=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
    (folder/"history.txt").write_bytes((OUT/"history.txt").read_bytes())
    if not (OUT/"evaluation.json").exists():
        confirm(OUT/"evaluation.json",dict(seconds=time.perf_counter()-start,cpu=time.process_time()-cpu))
    checks=dict(frozen=lock,lock_sha256=seal(lock),tests=read("tests.json"),candidate=ca,reference=ref,
        candidate_sha256=seal(ca),reference_sha256=seal(ref),failed=failed,inputs=inputs,
        primary=main or dict(decision="incomplete"),counts={k:len(v) for k,v in tables.items()},
        timing={k:read(k+".json") for k in ["evaluation"]+
                [s+"_"+b+"_time" for s in ("candidate","reference") for b in BANKS]
                if (OUT/(k+".json")).exists()},files={p.name:digest(p) for p in folder.iterdir()})
    confirm(folder/"checks.json",checks)
    print(folder.parent.name,seal(checks),checks["primary"],failed)


if __name__=="__main__":
    first,second=OUT/"public",ROOT/"runs/rebuild038/public"
    run(first)
    run(second)
    check({f.name:digest(f) for f in first.iterdir()}=={f.name:digest(f) for f in second.iterdir()}
          and all(p.read_bytes()==(second/p.name).read_bytes() for p in first.iterdir()),"double export")
    print("byte match")
