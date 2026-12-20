"""锁定不含参考的主判定和同步去一后，连接历史 R 作辅助评分。"""
import csv
import json
from pathlib import Path
import subprocess
import sys

from freeze022 import KEYS, LOCK, NEW, OUT, ROOT, digest, frozen, require, save
from metrics022 import diagnostics, reference_stats
from run022 import COUNTS, FIELDS, collect
from summarize022 import rebuild, verify


def references():
    old = {}
    with (ROOT/"reports/020/repeat.csv").open(encoding="utf8",newline="") as f:
        for x in csv.DictReader(f):
            if x["method"]=="T":
                key = int(x["stream"]),int(x["b"]),int(x["r"])
                require(key not in old and int(x["m"])==200,"reference keys")
                old[key] = float(x["R"]) if x["R"] else None
    require(set(old)=={(s,b,r) for s,b in KEYS for r in (5,20)} and
            all(x==old[0,b,20] for (s,b,r),x in old.items()),"reference drift")
    return [old[0,b,20] for b in range(200)]


def write(path,rows):
    with path.open("w",encoding="utf8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return digest(path)


def export(folder):
    lock,plans = frozen()
    items,receipt,leaves,gate = collect(plans)
    ref = references()
    rows = [dict(stream=a,b=b,panel=p,group=k,m=200 if p=="M" else 100,r=20 if k=="J" else 5,
                 **{v:items[a,b,p,k][v] for v in FIELDS}) for p,k in NEW for a,b in KEYS]
    counts = []
    for s in (0,1):
        for p in ("M","L","Rhalf"):
            for k in ("I","B1","B2","B3","J"):
                sub = [items[s,b,p,k] for b in range(200)]
                counts.append(dict(stream=s,panel=p,group=k,n=len(sub),
                    **{field:sum(x[field] for x in sub) for field in COUNTS}))
    folder.mkdir(parents=True,exist_ok=True)
    hashes = {}
    for name,records in [("repeat",rows),("summary",gate["primary"]["streams"]),("leave_one",leaves),
                         ("diagnostics",diagnostics(items)),("reference",reference_stats(items,ref)),
                         ("counts",counts)]:
        path = folder/(name+".csv")
        hashes[path.name] = write(path,records)
    result = rebuild(folder,receipt,gate)
    tests = subprocess.run([sys.executable,"-B","-m","unittest","discover","-s","tools",
                            "-p","test_*022.py","-v"],cwd=ROOT,capture_output=True,encoding="utf8",check=True)
    passed = [x.split()[0] for x in tests.stderr.splitlines() if x.endswith(" ... ok")]
    require(passed and f"Ran {len(passed)} tests" in tests.stderr,"tests")
    times = json.loads((OUT/"times.json").read_bytes())
    cost = dict(stages=times,new_rows=len(rows),new_reads=sum(x["m"]*x["r"] for x in rows),
                reused_I=400000,reused_J=1600000,each_path_reads=1600000)
    save(folder/"checks.json",dict(frozen=lock,lock_sha256=digest(LOCK),gate=gate,receipt=receipt,
         decision_sha256=digest(OUT/"decision.json"),public_rebuild=result,csv_sha256=hashes,
         tests=passed,cost=cost,invalid_new=sum(1-x["valid"] for x in rows)))
    print(verify(folder))


if __name__=="__main__":
    export(Path(sys.argv[1]) if len(sys.argv)>1 else OUT/"public")
