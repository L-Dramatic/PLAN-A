"""从逐块收据导出，两个独立目录必须逐字节一致。"""
from collections import defaultdict
import csv
from pathlib import Path
import shutil
from freeze041 import OUT, ROOT, B, CHUNK, J, Ks, CONFIG, confirm, check, digest, seal, read, get_plan, frozen
from metrics041 import curves
from pair041 import verify,chunk
import numpy as np
from figure041 import draw


def write(path,rows):
    rows=iter(rows)
    first=next(rows)
    with path.open("x",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(first),lineterminator="\n")
        w.writeheader()
        w.writerow(first)
        w.writerows(rows)


def export(folder):
    lock=frozen()
    ca,ref,pair=verify(lock)
    folder.mkdir(parents=True,exist_ok=True)
    tables=defaultdict(list)
    write(folder/"predictions.csv",lock["forecast"])
    shutil.copyfile(OUT/"history.txt",folder/"history.txt")
    for bank in pair["blocks"]:
        plan,_=get_plan(bank)
        bind=ca["done"][bank]["binding"]
        data=[]
        for i in range(0,B,CHUNK):
            mat,doc,h=chunk(bank,plan[i:i+CHUNK],ca,ref)
            check(h==pair["blocks"][bank][i//CHUNK],"paired")
            if i:
                check(cols==doc["fields"],"schema")
            cols=doc["fields"]
            data.append(mat)
            tables["audit"].extend(doc["audit"])
        data=np.concatenate(data)
        for ai,attr in enumerate(bind["attrs"]):
            mat=data[:,:,2*ai:2*ai+2]
            def repeats():
                for b in range(B):
                    for i,c in enumerate(CONFIG):
                        for u,unit in enumerate(bind["units"]):
                            for j,k in enumerate(Ks):
                                yield dict(bank=bank,attr=attr,unit=unit,b=b,config=c,k=k,groups=J if k<2000 else 1,
                                           **dict(zip(cols,mat[b,i,u,j],strict=True)))
            write(folder/f"repeat_{bank}_{attr}.csv",repeats())
            pred=[r for r in lock["forecast"] if (r["bank"],r["attr"])==(bank,attr)]
            for name,rows in curves(bank,attr,mat,cols,pred).items():
                tables[name].extend(rows)
    for k,rows in tables.items():
        write(folder/(k+".csv"),rows)
    if "cifar10" in pair["blocks"] and "P" in ca["done"]["cifar10"]["binding"]["attrs"]:
        draw(tables,folder/"budget.svg")
    hashes={f.name:digest(f) for f in folder.iterdir() if f.name!="checks.json"}
    checks=dict(lock=seal(lock),frozen=lock,tests=read("tests.json"),
                inputs={b:read(b+".json") for b in pair["blocks"]},candidate=ca,reference=ref,
                pair=pair,files=hashes,rows={k:len(v) for k,v in tables.items()},
                timing={s+"_"+b:read(s+"_"+b+"_time.json") for s in ("candidate","reference") for b in pair["blocks"]})
    confirm(folder/"checks.json",checks)
    print(seal(checks),checks["rows"],flush=True)


if __name__=="__main__":
    export(OUT/"public")
    export(ROOT/"runs/rebuild041/public")
    a,b=OUT/"public",ROOT/"runs/rebuild041/public"
    check({p.name:digest(p) for p in a.iterdir()}=={p.name:digest(p) for p in b.iterdir()},"rebuild")
    print("identical",len(list(a.iterdir())))
