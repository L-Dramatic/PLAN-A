"""先验证预测已封存，再枚举经验总体。导出时只读本轮文件。"""
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np

from freeze026 import BANKS, LOCK, M, OUT, check, confirm, digest, frozen, save, seal
from metrics026 import assess, truth
from predict026 import collect, load
from summarize026 import rebuild, verify


def predictions(bank,lock,plan):
    folder = OUT/bank
    receipt = json.loads((folder/"inputs.json").read_bytes())
    check(receipt["lock"]==seal(lock) and receipt["files"]==lock["inputs"][bank],"input receipt")
    v,items,end = collect(folder,receipt,plan)
    check(json.loads((folder/"sealed.json").read_bytes())==end,"seal")
    return v,items,end


def evaluate(bank,lock,plan):
    folder = OUT/bank
    start = time.perf_counter()
    v,items,end = predictions(bank,lock,plan)
    x,y,_ = load(bank,lock)
    tau,lo,hi,info = truth(x,y)
    del x,y
    path = folder/"target.npz"
    if not path.exists():
        with path.open("xb") as f:
            np.savez(f,tau=tau,lo=lo,hi=hi)
    with np.load(path,allow_pickle=False) as z:
        check(all(np.array_equal(z[k],a) for k,a in zip(("tau","lo","hi"),(tau,lo,hi))),"target")
    result,_ = assess(bank,v,items,(tau,lo,hi,info))
    confirm(folder/"decision.json",dict(sealed=end,target_sha256=digest(path),**result))
    if not (folder/"timing.json").exists():
        save(folder/"timing.json",dict(seconds=time.perf_counter()-start))
    print(bank,result["verdict"],info,flush=True)


def write(folder,tables):
    folder.mkdir(parents=True,exist_ok=True)
    hashes = {}
    for name,rows in tables.items():
        p = folder/(name+".csv")
        with p.open("x",encoding="utf8",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        hashes[p.name] = digest(p)
    return hashes


def export(folder,lock,plans):
    tables,banks = {},{}
    for bank,plan in plans.items():
        src = OUT/bank
        if (src/"failure.json").exists():
            banks[bank] = dict(verdict="incomplete",failure=json.loads((src/"failure.json").read_bytes()))
            continue
        v,items,end = predictions(bank,lock,plan)
        rec = json.loads((src/"decision.json").read_bytes())
        path = src/"target.npz"
        check(rec["sealed"]==end and rec["target_sha256"]==digest(path),"binding")
        with np.load(path,allow_pickle=False) as z:
            result,part = assess(bank,v,items,(z["tau"],z["lo"],z["hi"],rec["target"]))
        del v
        check(all(rec[k]==value for k,value in result.items()),"verdict")
        banks[bank] = dict(**rec,inputs=json.loads((src/"inputs.json").read_bytes()),
            timing=json.loads((src/"timing.json").read_bytes()),decision_sha256=digest(src/"decision.json"))
        for k,rows in part.items():
            tables.setdefault(k,[]).extend(rows)
    hashes = write(folder,tables)
    result = rebuild(folder,banks,lock["budget"]["B"],lock["budget"]["chunk"],lock["budget"]["Q"])
    save(folder/"checks.json",dict(frozen=lock,lock_sha256=digest(LOCK),banks=banks,public=result,
                                  tests=json.loads((OUT/"tests.json").read_bytes()),csv_sha256=hashes))
    print(verify(folder))


if __name__=="__main__":
    lock,plans = frozen()
    if len(sys.argv)>1:
        export(Path(sys.argv[1]),lock,plans)
    else:
        for name in BANKS:
            if (OUT/name/"failure.json").exists():
                continue
            try:
                evaluate(name,lock,plans[name])
            except (ValueError,OSError,FloatingPointError) as exc:
                print(name,"incomplete",type(exc).__name__,str(exc),file=sys.stderr)
                confirm(OUT/name/"failure.json",dict(stage="evaluation",reason=type(exc).__name__))
