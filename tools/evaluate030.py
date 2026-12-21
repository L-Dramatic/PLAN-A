"""核验全部封存后开放真值。两次导出只使用封存文件。"""
import csv
import hashlib
import json
from pathlib import Path
import sys
import time
import tracemalloc

import numpy as np

from freeze030 import LOCK,OUT,check,confirm,digest,frozen,save,seal
from metrics030 import analysis
from predict030 import bind,collect
from summarize030 import rebuild,verify


def read(name):
    return json.loads((OUT/name).read_bytes())


def evaluate(lock,plan):
    receipt,end = read("inputs.json"),read("sealed.json")
    binding = bind(lock,receipt)
    check(binding==end["binding"] and set(end["done"])|set(end["failed"])==set(lock["budget"]["config"]),
          "binding")
    blocks = {}
    for c,h in end["done"].items():
        v,items,signature = collect(OUT,binding,c,plan)
        check(h==signature,"prediction")
        blocks[c] = (v,items)
    fc = read("forecast.json")
    path = OUT/"target.npz"
    check(fc["inputs"]==seal(receipt) and fc["lock"]==seal(lock) and
          digest(path)==fc["target_sha256"],"forecast")
    with np.load(path,allow_pickle=False) as z:
        targets = dict(z)
    check(list(targets)==receipt["available"] and all(hashlib.sha256(x.astype("<f8").tobytes()).hexdigest()
          ==fc["truth"][i]["sha256"] for i,x in targets.items()),"targets")
    result,tables = analysis(blocks,targets,fc)
    return result,tables,fc


def write(folder,tables,fc):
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
    save(folder/"forecast.json",fc)
    return hashes


def run(folder=None):
    lock,plan = frozen()
    start = time.perf_counter()
    cpu = time.process_time()
    if folder is None:
        tracemalloc.start()
    rec,tables,fc = evaluate(lock,plan)
    if folder is None:
        confirm(OUT/"decision.json",rec)
        if not (OUT/"eval_time.json").exists():
            save(OUT/"eval_time.json",dict(cpu=time.process_time()-cpu,seconds=time.perf_counter()-start,
                                          peak_bytes=tracemalloc.get_traced_memory()[1]))
        tracemalloc.stop()
        print(rec)
        return
    check(rec==read("decision.json"),"decision")
    hashes = write(folder,tables,fc)
    audit = rebuild(folder,rec,lock["budget"])
    save(folder/"checks.json",dict(frozen=lock,lock_sha256=digest(LOCK),result=rec,public=audit,
        tests=read("tests.json"),inputs=read("inputs.json"),decision_sha256=digest(OUT/"decision.json"),
        sealed=read("sealed.json"),forecast_sha256=digest(OUT/"forecast.json"),
        predict=read("memory.json"),evaluate=read("eval_time.json"),csv_sha256=hashes))
    print(verify(folder))


if __name__=="__main__":
    run(Path(sys.argv[1]) if len(sys.argv)>1 else None)
