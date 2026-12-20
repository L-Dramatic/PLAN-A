"""021 只从通过校验的本地断点导出聚合量。"""
import csv
import json
from pathlib import Path
import subprocess
import sys

from freeze021 import LOCK, OUT, ROOT, digest, frozen, require, save
from metrics021 import FIELDS, KEYS, diagnostics
from run021 import STAGES, complete
from summarize021 import rebuild, verify


def write(path,rows):
    with path.open("w",encoding="utf8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return digest(path)


def export(folder):
    lock,plans = frozen()
    items,gate,leaves,receipt = complete(plans)
    stats,changes,covs = diagnostics(items)
    rows = [dict(stream=a,b=b,stage=stage,m=200,r=5,**{k:items[a,b,stage][k] for k in FIELDS})
            for stage in STAGES for a,b in KEYS]
    folder.mkdir(exist_ok=True,parents=True)
    hashes = {}
    for name,lines in [("repeat",rows),("summary",stats),("changes",changes),("covariance",covs),
                       ("leave_one",leaves)]:
        path = folder/(name+".csv")
        hashes[path.name] = write(path,lines)
    result = rebuild(folder,gate,receipt["blocks"])
    tests = subprocess.run([sys.executable,"-B","-m","unittest","discover","-s","tools",
                            "-p","test_*021.py","-v"],cwd=ROOT,capture_output=True,encoding="utf8",check=True)
    passed = [x.split()[0] for x in tests.stderr.splitlines() if x.endswith(" ... ok")]
    require(passed and f"Ran {len(passed)} tests" in tests.stderr,"tests")
    times = json.loads((OUT/"times.json").read_bytes())
    fields = "floor clip fallback invalid_q zero_g zero_v den_tiny den_nonpos z_nan z_inf".split()
    counts = {}
    for stage in STAGES:
        for a in range(2):
            line = [x for x in rows if x["stream"]==a and x["stage"]==stage]
            counts[f"{stage}_{a}"] = {k:sum(x[k] for x in line) for k in fields}
    cost = dict(stages=times,new_rows=len(rows),new_reads=len(rows)*1000,reused_I=400000,
                reused_J=1600000,all_four_blocks=1600000)
    save(folder/"checks.json",dict(frozen=lock,lock_sha256=digest(LOCK),gate=gate,verified=receipt,
         public_rebuild=result,csv_sha256=hashes,tests=passed,anomalies=counts,cost=cost,
         invalid_rows=sum(1-x["valid"] for x in rows)))
    print(verify(folder))


if __name__=="__main__":
    export(Path(sys.argv[1]) if len(sys.argv)>1 else OUT/"public")
