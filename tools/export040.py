"""封存后离线导出。输入仅为 040 阶段块与公开历史表。"""
import csv
from collections import defaultdict
from pathlib import Path
import sys
import time
import numpy as np
from freeze040 import chunk,frozen,receipt,AXES,MOVES,CONTRASTS
from source040 import (B,CHUNK,REFS,OUT,ROOT,PUB,plan,read,fields,digest,check,confirm,seal,
                       Ks,J,SIZE,Q,CHECKS)
from metrics040 import process
from figure040 import draw

MOMENT=[k for r in ("out","rand") for k in [r,r+"2",*[r+"_"+a for a in AXES]]]
MOMENT+=["out_rand","g2_replica","g2_ratio_orig","g2_ratio_plug"]


def put(folder,name,rows,counts):
    def cell(x):
        if isinstance(x,(float,np.floating)):
            check(np.isfinite(x),"nonfinite")
            return format(x,".17g")
        return x
    with (folder/(name+".csv")).open("x",encoding="utf8",newline="") as f:
        n=0
        for v in rows:
            if n==0:
                keys=list(v)
                w=csv.writer(f,lineterminator="\n")
                w.writerow(keys)
            w.writerow([cell(v[k]) for k in keys])
            n+=1
    counts[name]=n


def panels(bank,pre,post,t):
    p=plan(bank)
    info=CHECKS["inputs"][bank]
    pack=defaultdict(list)
    diagnostics=[]
    maxerr=0.
    for i in range(0,B,CHUNK):
        a,ac,ah=chunk("predict",bank,i,p,pre["prior"])
        b,bc,bh=chunk("pair",bank,i,p,post["prior"])
        check(ah==pre["blocks"][bank][i//CHUNK] and bh==post["blocks"][bank][i//CHUNK],"receipts")
        for key in ("coeff","pred"):
            pack[key].append(a[key])
        for key,mat in b.items():
            pack[key].append(mat)
        maxerr=max(maxerr,bc["error"])
        for z in ac:
            for tag,audits in z["audit"].items():
                for j,item in enumerate(audits):
                    t["audit"].append(dict(bank=bank,b=z["b"],panel=tag,attr=info["attrs"][j//2],
                         unit=info["units"][j%2],derivative=z["derivative"],means=z["means"],**item))
            maxerr=max(maxerr,z["means"])
        for k,n in enumerate(Ks):
            sl=slice(k*J,(k+1)*J)
            mat=a["reference"][:,:,:,sl,:]
            cols=dict(zip(fields(True),np.moveaxis(mat,-1,0)))
            diag=dict(groups=np.full(mat.shape[:3],mat.shape[3]),H_mean=cols["Orig"].mean(-1),
                      H_min=cols["Orig"].min(-1),H_max=cols["Orig"].max(-1),
                      min_abs_p=abs(cols["p"]).min(-1),max_abs_F=abs(cols["F"]).max(-1))
            diag.update({key:value.sum(-1) for key,value in list(cols.items())[6:]})
            for j,r,u in np.ndindex(CHUNK,2,4):
                diagnostics.append(dict(bank=bank,attr=info["attrs"][u//2],unit=info["units"][u%2],
                    b=i+j,H=REFS[r+1],k=n,**{key:val[j,r,u] for key,val in diag.items()}))
    return {k:np.concatenate(v) for k,v in pack.items()},diagnostics,maxerr


def export_bank(folder,bank,pre,post,t,counts):
    x,diag,err=panels(bank,pre,post,t)
    info=CHECKS["inputs"][bank]
    units=info["units"]
    main=None
    put(folder,"reference_"+bank,diag,counts)
    del diag
    for attr in sorted(info["attrs"],key=lambda s:s!="P"):
        j=info["attrs"].index(attr)
        sl=slice(2*j,2*j+2)
        for l,m in ((1,64),(0,32)):
            base=dict(bank=bank,attr=attr,m=m)
            v=process(t,bank,attr,units,m,*(x[n][:,sl,l] for n in ("moment","risk","delta","coeff","pred")))
            if v:
                main=v
            for b,u,h in np.ndindex(B,2,3):
                d,s,a,y,c,flag=x["coeff"][b,2*j+u,l,h]
                t["coefficients"].append(dict(**base,unit=units[u],b=b,H=REFS[h],D=d,
                    As=s if not flag else "NA",Ax=a if not flag else "NA",AH=y if not flag else "NA",
                    Ac=c if not flag else "NA",invalid=int(flag)))
        def moments():
            for b,u,l,k in np.ndindex(B,2,2,8):
                yield dict(bank=bank,attr=attr,unit=units[u],b=b,m=(32,64)[l],k=Ks[k],
                           **dict(zip(MOMENT,x["moment"][b,2*j+u,l,k],strict=True)))
        put(folder,"moment_"+bank+"_"+attr,moments(),counts)
    return main,err


def run(folder):
    lock=frozen()
    start,cpu=time.perf_counter(),time.process_time()
    phases={s:receipt(s) for s in ("predict","pair")}
    pre,post=[p["doc"] for p in phases.values()]
    check(post["prior"]==seal(pre) and pre["prior"]==lock["source"],"sequence")
    folder.mkdir(exist_ok=False,parents=True)
    tables=defaultdict(list)
    counts={}
    errors={}
    primary=None
    for b in SIZE:
        result,errors[b]=export_bank(folder,b,pre,post,tables,counts)
        if result:
            primary=result
    with (PUB/"forecast.csv").open() as f:
        for row in csv.DictReader(f):
            if row["score"]=="Orig":
                tables["legacy"].append({k:row[k] for k in ("bank","attr","m","k","D","A","pred")})
    for name,rows in tables.items():
        put(folder,name,rows,counts)
    for name in ("history.txt","source.json"):
        (folder/name).write_bytes((OUT/name).read_bytes())
    draw(folder)
    if not (OUT/"export_time.json").exists():
        confirm(OUT/"export_time.json",dict(seconds=time.perf_counter()-start,cpu=time.process_time()-cpu))
    checks=dict(frozen=lock,lock_sha256=seal(lock),tests=read("tests"),phases=phases,counts=counts,
        max_moment_or_full_error=errors,primary=primary,invalid=sum(v["invalid"]!=0 for v in tables["coefficients"]),
        files={f.name:digest(f) for f in folder.iterdir()},export_time=read("export_time"),
        delivery={k:digest(ROOT/"tools"/k) for k in ("export040.py","figure040.py","summarize040.py")})
    confirm(folder/"checks.json",checks)
    print(folder.parent.name,seal(checks),primary,checks["invalid"],errors)


if __name__=="__main__":
    first,second=OUT/"public",ROOT/"runs/rebuild040/public"
    run(first)
    run(second)
    check({p.name for p in first.iterdir()}=={p.name for p in second.iterdir()}
          and all(p.read_bytes()==(second/p.name).read_bytes() for p in first.iterdir()),"double export")
    print("byte match")
