"""两阶段验收后，按 b、单元和查询规模导出聚合量。"""
import numpy as np
from score039 import fields,RULES,FLAGS,COUNTS,COLS
from freeze039 import Ks,Q,J,UNITS
from metrics039 import analyze,transfer
import csv
import time
from freeze039 import (OUT,ROOT,CONFIG,BANKS,SIZE,B,CHUNK,check,confirm,seal,digest,
                       frozen,get_plan,read,unpack,structure)
from predict039 import chunks,receipt,binding


def aggregate(values,hx,ref=False):
    fields_here=fields(ref)
    g=dict(zip(fields_here,values.T))
    h=hx[:,fields(True).index("Orig")]
    for j,k in enumerate(Ks):
        a=slice(j*J,(j+1)*J)
        n=1 if k==Q else J
        data=dict(k=k,groups=n,H=h[a].mean(),min_abs_p=abs(g["p"][a]).min(),max_abs_F=abs(g["F"][a]).max())
        check(len(h[a])==n,"groups")
        for key in FLAGS+COUNTS:
            if key in g:
                data[key]=int(g[key][a].sum())
        if not ref:
            for key in RULES:
                y=g[key][a]
                err=y-h[a]
                data[key]=y.mean()
                data["err_"+key]=err.mean()
                data["loss_"+key]=(err*err).mean()
                data["maxerr_"+key]=abs(err).max()
        yield data


def extract(bank,lock,ca,ref,t,write):
    cb=binding(bank,lock)
    rb=binding(bank,lock,seal(ca))
    check(ca["done"][bank]["binding"]==cb and ref["done"][bank]["binding"]==rb,"binding")
    plan,_=get_plan(bank)
    R,M=SIZE[bank]
    rows={a:[] for a in cb["attrs"]}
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
                    t["reference"].extend(dict(**key,**v) for v in aggregate(hx,hx,True))
                    for name,(m,r) in CONFIG.items():
                        item=x["out"][name]["vals"][k]
                        rows[attr].extend(dict(**key,m=m,r=r,**v) for v in aggregate(item,hx))
                        g=dict(zip(fields(False),item[-1]))
                        rh=dict(zip(fields(True),hx[-1]))
                        t["components"].append(dict(**key,m=m,r=r,
                            **{p:g[p] for p in COLS+RULES},H=rh["Orig"],
                            **{p+"_H":rh[p] for p in COLS[:-1]}))
                    if b in (0,B-1):
                        for tag,info in {**x["out"],**z["out"]}.items():
                            t["endpoints"].append(dict(**key,config=tag,**info["audits"][k]))
    main=None
    for attr in sorted(rows,key=lambda a:a!="P"):
        vals=rows.pop(attr)
        result=analyze(bank,attr,vals,t,lock["forecast"])
        if result:
            main=result
        write("repeat_"+bank+"_"+attr,vals)
    return main


def run(folder):
    lock=frozen()
    ca,ref=[receipt(k,lock) for k in ("candidate","reference")]
    start,cpu=time.perf_counter(),time.process_time()
    tables={k:[] for k in ("reference","endpoints","summary","risk","comparison","increment",
                            "components","leave_one","crossings","forecast","mae","transfer")}
    failed={}
    main=None
    inputs={}
    counts={}
    folder.mkdir(exist_ok=False,parents=True)
    def write(name,rows):
        counts[name]=len(rows)
        if rows:
            with (folder/(name+".csv")).open("x",encoding="utf8",newline="") as fp:
                w=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
    for bank in BANKS:
        if bank not in ref["done"]:
            failed[bank]="incomplete"
            continue
        inputs[bank]=read(bank+".json")
        v=extract(bank,lock,ca,ref,tables,write)
        if v:
            main=v
    with (ROOT/"reports/038/repeat.csv").open() as f:
        transfer(list(csv.DictReader(f)),tables,"038")
    transfer(tables["components"],tables,"039")
    for name,rows in tables.items():
        write(name,rows)
    (folder/"history.txt").write_bytes((OUT/"history.txt").read_bytes())
    if not (OUT/"evaluation.json").exists():
        confirm(OUT/"evaluation.json",dict(seconds=time.perf_counter()-start,cpu=time.process_time()-cpu))
    checks=dict(frozen=lock,lock_sha256=seal(lock),tests=read("tests.json"),candidate=ca,reference=ref,
        candidate_sha256=seal(ca),reference_sha256=seal(ref),failed=failed,inputs=inputs,
        primary=main or dict(decision="incomplete"),counts=counts,
        timing={k:read(k+".json") for k in ["evaluation"]+
                [s+"_"+b+"_time" for s in ("candidate","reference") for b in BANKS]
                if (OUT/(k+".json")).exists()},files={p.name:digest(p) for p in folder.iterdir()})
    confirm(folder/"checks.json",checks)
    print(folder.parent.name,seal(checks),checks["primary"],failed)


if __name__=="__main__":
    first,second=OUT/"public",ROOT/"runs/rebuild039/public"
    run(first)
    run(second)
    check({f.name:digest(f) for f in first.iterdir()}=={f.name:digest(f) for f in second.iterdir()}
          and all(p.read_bytes()==(second/p.name).read_bytes() for p in first.iterdir()),"double export")
    print("byte match")
