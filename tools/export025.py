"""从 025 汇总断点离线重建，不模拟。"""
import csv
import json
from pathlib import Path
import sys

from run025 import AUDIT, LOCK, OUT, collect, digest, encode, frozen, require, save
from summarize025 import rebuild, verify


def write(folder,tables):
    folder.mkdir(parents=True,exist_ok=True)
    hashes = {}
    for name,rows in tables.items():
        path = folder/(name+".csv")
        fields = list(dict.fromkeys(k for row in rows for k in row))
        if name=="blocks":
            head = "i j m r b n naive lcv e floor nonpositive".split()
            fields = head+sorted(set(fields)-set(head))
        with path.open("x",encoding="utf8",newline="") as f:
            w = csv.DictWriter(f,fieldnames=fields,lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        hashes[path.name] = digest(path)
    return hashes


def export(folder):
    lock = frozen()
    gate,tables = collect(lock)
    decision = OUT/"decision.json"
    require(encode(gate)==decision.read_bytes(),"gate")
    hashes = write(folder,tables)
    public = rebuild(folder,lock)
    require(public["gate"]==gate,"independent")
    save(folder/"checks.json",dict(frozen=lock,lock_sha256=digest(LOCK),decision_sha256=digest(decision),
         csv_sha256=hashes,public=public,audit=json.loads(AUDIT.read_bytes()),
         timing=json.loads((OUT/"timing.json").read_bytes())))
    print(verify(folder))


if __name__=="__main__":
    export(Path(sys.argv[1]) if len(sys.argv)>1 else OUT/"public")
