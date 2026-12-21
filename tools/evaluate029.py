"""核验全部封存后开放真值。两次导出只使用封存文件。"""
import csv
import json
from pathlib import Path
import sys
import time
import tracemalloc

import numpy as np

from freeze029 import LOCK,OUT,load,check,confirm,digest,frozen,save,seal
from metrics029 import analysis,truth
from pilot029 import collect as pilots,binding as pilot_binding
from predict029 import bind,collect
from summarize029 import rebuild,verify


def read(name):
    return json.loads((OUT/name).read_bytes())


def evaluate(lock,plan,first):
    receipt,end = read("inputs.json"),read("sealed.json")
    binding = bind(lock,receipt,plan)
    check(binding==end["binding"] and set(end["done"])|set(end["failed"])==set(lock["budget"]["config"]),
          "binding")
    blocks = {}
    for c,h in end["done"].items():
        v,items,signature = collect(OUT,binding,c,plan)
        check(h==signature,"prediction")
        blocks[c] = (v,items)
    pilot,choices = pilots(OUT,pilot_binding(receipt),plan)
    check(choices==read("choices.json") and not end["failed"],"coverage")
    path = OUT/"target.npz"
    if first:
        xs,y,_ = load(lock)
        targets,info = truth(xs,y)
        del xs,y
        if not path.exists():
            with path.open("xb") as f:
                np.savez(f,**targets)
        with np.load(path,allow_pickle=False) as z:
            check(all(np.array_equal(z[k],a) for k,a in targets.items()),"target")
        confirm(OUT/"target.json",dict(sha256=digest(path),truth=info,upstream=seal(end)))
    record = read("target.json")
    check(record["upstream"]==seal(end) and record["sha256"]==digest(path),"target seal")
    with np.load(path,allow_pickle=False) as z:
        result,tables = analysis(blocks,dict(z),pilot)
    return dict(**result,target=record),tables


def write(folder,tables):
    folder.mkdir(parents=True,exist_ok=True)
    hashes = {}
    for name,rows in tables.items():
        if not rows:
            continue
        p = folder/(name+".csv")
        with p.open("x",encoding="utf8",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        hashes[p.name] = digest(p)
    return hashes


def run(folder=None):
    lock,plan = frozen()
    start = time.perf_counter()
    if folder is None:
        tracemalloc.start()
    rec,tables = evaluate(lock,plan,folder is None)
    if folder is None:
        confirm(OUT/"decision.json",rec)
        if not (OUT/"eval_time.json").exists():
            save(OUT/"eval_time.json",dict(seconds=time.perf_counter()-start,
                                          peak_bytes=tracemalloc.get_traced_memory()[1]))
        tracemalloc.stop()
        print(rec)
        return
    check(rec==read("decision.json"),"decision")
    hashes = write(folder,tables)
    audit = rebuild(folder,rec,lock["budget"])
    save(folder/"checks.json",dict(frozen=lock,lock_sha256=digest(LOCK),result=rec,public=audit,
        tests=read("tests.json"),inputs=read("inputs.json"),decision_sha256=digest(OUT/"decision.json"),
        sealed=read("sealed.json"),choices=read("choices.json"),
        predict=read("memory.json"),evaluate=read("eval_time.json"),csv_sha256=hashes))
    print(verify(folder))


if __name__=="__main__":
    run(Path(sys.argv[1]) if len(sys.argv)>1 else None)
