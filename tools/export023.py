"""只从已核验的 023 本地断点离线导出。"""
import csv
import json
from pathlib import Path
import subprocess
import sys

from freeze023 import LOCK, OUT, ROOT, digest, frozen, require, save
from run023 import collect
from summarize023 import rebuild, verify


def write(folder,tables):
    folder.mkdir(exist_ok=True,parents=True)
    hashes = {}
    for name,rows in tables.items():
        path = folder/(name+".csv")
        with path.open("w",encoding="utf8",newline="") as f:
            w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        hashes[path.name] = digest(path)
    return hashes


def export(folder):
    lock,lookup,jobs = frozen()
    inputs = json.loads((OUT/"inputs.json").read_bytes())
    record,tables = collect(lock,lookup,jobs,inputs)
    hashes = write(folder,tables)
    result = rebuild(folder,record,lock["predictions"]["qnli"]["p"])
    tests = subprocess.run([sys.executable,"-B","-m","unittest","discover","-s","tools",
                            "-p","test_*023.py","-v"],cwd=ROOT,capture_output=True,encoding="utf8",check=True)
    passed = [x.split()[0] for x in tests.stderr.splitlines() if x.endswith(" ... ok")]
    require(passed and f"Ran {len(passed)} tests" in tests.stderr,"tests")
    times = json.loads((OUT/"times.json").read_bytes())
    rows = tables["repeat"]
    cost = dict(stages=times,unique=len(jobs),logical=len(rows),each_path_reads=1600000,
                unique_reads=sum(len(x["m"])*len(x["g"]) for x in jobs),distinct_cells=8000,
                logical_reads=sum(x["m"]*x["r"] for x in rows))
    counts = {}
    for a in (0,1):
        for m in (100,200):
            for r in (5,20):
                part = [x for x in rows if x["a"]==a and x["m"]==m and x["r"]==r]
                fields = "floor clip fallback invalid_q zero_g zero_v den_tiny den_nonpos z_nan z_inf valid".split()
                counts[f"{a}_{m}_{r}"] = dict(n=len(part),**{k:sum(x[k] for x in part) for k in fields})
    save(folder/"checks.json",dict(frozen=lock,lock_sha256=digest(LOCK),inputs=inputs,record=record,
         decision_sha256=digest(OUT/"decision.json"),public_rebuild=result,csv_sha256=hashes,
         tests=passed,cost=cost,anomalies=counts,invalid=sum(1-x["valid"] for x in rows)))
    print(verify(folder))


if __name__=="__main__":
    export(Path(sys.argv[1]) if len(sys.argv)>1 else OUT/"public")
