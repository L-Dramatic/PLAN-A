"""完整回读全部预测后才计算真值。两次导出均不再接触训练库。"""
import csv
import json
from pathlib import Path
import sys

import numpy as np

from freeze027 import LOCK,OUT,check,confirm,digest,frozen,save,seal
from metrics027 import assess,truth
from predict027 import collect,load
from summarize027 import rebuild,verify


def read(name):
    return json.loads((OUT/name).read_bytes())


def predictions(lock,plan):
    receipt = read("inputs.json")
    check(receipt["lock"]==seal(lock) and receipt["files"]==lock["inputs"],"receipt")
    v,items,end = collect(OUT,receipt,plan)
    check(read("sealed.json")==end,"seal")
    return v,items,end


def evaluate(lock,plan):
    v,items,end = predictions(lock,plan)
    xs,y,_ = load(lock)
    targets,info = truth(xs,y)
    del xs,y
    path = OUT/"target.npz"
    if not path.exists():
        with path.open("xb") as f:
            np.savez(f,**targets)
    with np.load(path,allow_pickle=False) as z:
        check(z.files==list(targets) and all(np.array_equal(z[i],a) for i,a in targets.items()),"target")
    result,_ = assess(v,items,targets)
    confirm(OUT/"decision.json",dict(sealed=end,target_sha256=digest(path),target=info,**result))
    print(result,info)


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


def export(folder,lock,plan):
    v,items,end = predictions(lock,plan)
    rec = read("decision.json")
    path = OUT/"target.npz"
    check(rec["sealed"]==end and rec["target_sha256"]==digest(path),"binding")
    with np.load(path,allow_pickle=False) as z:
        result,tables = assess(v,items,dict(z))
    check(all(rec[k]==value for k,value in result.items()),"decision")
    hashes = write(folder,tables)
    result = rebuild(folder,rec,lock["budget"])
    save(folder/"checks.json",dict(frozen=lock,lock_sha256=digest(LOCK),result=rec,public=result,
        tests=read("tests.json"),inputs=read("inputs.json"),decision_sha256=digest(OUT/"decision.json"),
        csv_sha256=hashes))
    print(verify(folder))


if __name__=="__main__":
    lock,plan = frozen()
    if len(sys.argv)==1:
        evaluate(lock,plan)
    else:
        export(Path(sys.argv[1]),lock,plan)
