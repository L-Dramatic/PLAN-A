"""只读已验证的预测与无参考判定，随后对齐旧表评分。"""
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from components020 import beta, bridge
from export018 import table
from freeze020 import LOCK, OUT, ROOT, digest, frozen, require, save, seal
from metrics020 import BATCH, KEYS, scores
from run020 import STAGES, finish
from summarize020 import check_gate, rebuild


def historical():
    with (ROOT/"reports/019/repeat.csv").open(encoding="utf8", newline="") as f:
        raw = list(csv.DictReader(f))
    old = {(x["method"],int(x["r"]),int(x["stream"]),int(x["b"])):x for x in raw}
    require(len(old)==len(raw) and set(old)==set(KEYS), "historical keys")
    for method,r,s,b in KEYS:
        require(old[method,r,s,b]["R"]==old[method,5,0,b]["R"], "reference mismatch")
    return old


def appendix(old):
    output = []
    for method,s in BATCH:
        by_r, reductions, ratios = [], {}, {}
        for r in (5,20):
            def col(k):
                return np.array([float(old[method,r,s,b][k]) for b in range(200)])
            c,a,u,f,lam,theta,ref = [col(k) for k in ("C","A","U","F","lambda","theta","R")]
            t = lam/r
            bias = (.5*t+.75*t*t)/99+.75*t*t/(100*(r-1))
            h = np.array([bridge(x,y) for x,y in zip(u,f/(1+bias))])
            by_r.append(np.stack([theta,c,a,h]).mean(-1))
            def rms(z):
                return np.sqrt(np.mean((z-ref)**2))
            reductions[str(r)] = {k:float(1-rms(x)/rms(c)) for k,x in (("H",h),("L",c*98/99))}
            ratios[str(r)] = float(np.mean(a/c))
        output.append(dict(method=method, stream=s, ratios=ratios, reduction=reductions,
                           gaps=dict(zip(("theta","C","A","H"), (by_r[0]/by_r[1]-1).tolist()))))
    return output


def join(rows, old):
    return [dict(**x,R=float(old[x["method"],x["r"],x["stream"],x["b"]]["R"])) for x in rows]


def levels(exploration, stats):
    current = {(x["method"],x["stream"]):x["g"] for x in stats if x["score"]=="C"}
    out = []
    for x in exploration:
        method,s = x["method"],x["stream"]
        for m,obs in ((100,x["gaps"]["C"]),(200,current[method,s])):
            theory = (1+beta(m,5,3.43/5))/(1+beta(m,20,3.43/20))-1
            out.append(dict(method=method,stream=s,m=m,theory=theory,observed=obs,
                            residual=obs-theory if obs is not None else None))
    return out


def write(out, rows, stats, leaves, exploration):
    out.mkdir(parents=True,exist_ok=True)
    hashes = {}
    for name, lines in [("repeat",rows),("summary",stats),("scores",scores(rows)),
                        ("leave_one",leaves),("scale",levels(exploration,stats))]:
        path = out/(name+".csv")
        table(path,lines)
        hashes[path.name] = digest(path)
    return hashes


def export(out):
    lock,plans = frozen()
    raw,receipt,gate,stats,leaves = finish(plans)
    require(seal(receipt)==gate["receipt_sha256"],"gate")
    old = historical()
    exploration = appendix(old)
    rows = join(raw,old)
    hashes = write(out,rows,stats,leaves,exploration)
    result = rebuild(out)
    check_gate(result,gate)
    tests = subprocess.run([sys.executable,"-B","-m","unittest","discover","-s","tools",
                            "-p","test_*020.py","-v"],cwd=ROOT,capture_output=True,encoding="utf8",check=True)
    passed = [x.split()[0] for x in tests.stderr.splitlines() if x.endswith(" ... ok")]
    require(passed and f"Ran {len(passed)} tests" in tests.stderr,"tests")
    times = json.loads((OUT/"times.json").read_bytes())
    counts = {k:len(list((OUT/"scalars").glob(k+"_*.json"))) for k in STAGES}
    require(set(counts.values())=={400},"counts")
    reads = {k:counts[k]*200*int(k[1:]) for k in STAGES}
    cost = dict(stages=times,checkpoint_counts=counts,new_reads=reads,new_total=sum(reads.values()),
                shared_Y_once=reads["S5"]+reads["S20"],reused_R_per_method=1200000)
    fields = "floor clip fallback invalid_q zero_g zero_v den_tiny den_nonpos z_nan z_inf".split()
    counts = {}
    for stage in STAGES:
        for s in (0,1):
            subset = [x for x in rows if x["method"]+str(x["r"])==stage and x["stream"]==s]
            counts[f"{stage}_{s}"] = {k:sum(x[k] for x in subset) for k in fields}
    save(out/"checks.json",dict(frozen=lock,lock_sha256=digest(LOCK),tests=passed,receipt=receipt,
         primary=gate,primary_sha256=digest(OUT/"decision.json"),cost=cost,
         scripts={p.name:digest(p) for p in (ROOT/"tools").glob("*020.py")},csv_sha256=hashes,
         public_rebuild=result,exploratory019=exploration,anomalies=counts,
         invalid_rows=sum(1-x["valid"] for x in rows)))
    print(result)


if __name__=="__main__":
    export(Path(sys.argv[1]) if len(sys.argv)>1 else OUT/"public")
