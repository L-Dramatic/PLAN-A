"""只校验输入、历史文件与补集设计，不读取 020 结果。"""
import json

import numpy as np

import freeze019 as prev
from freeze019 import ROOT, KEYS, PATHS, SOURCE, TRAK, digest, require, sha, split, verify
from run015 import save, seal

OUT = ROOT / "runs/report020"
LOCK = OUT / "lock.json"
TASK = "872aaaba3f21b6cb02972d7cfcdf6ba67bba51eef8e1cf9b797a9c1806d4ddb1"
CHECK = "5476e7747d6975e6aae1e5f5633f691ebe25e42bed843b4cca483d3a5b6feb26"
OLD = "2244b2fa86fba80d7a2cd227abf351c4016255d4bd1f3fc69761161960956bfe"
PINS = ["9d50d6f5ae555492f8020e66abeaae0d1ec2fb6d3253b71e82b43a4f1de6a2e9",
        "87c89273f4a747c88ad68e4d6d9c25ad75f0d5aa8cc0e2614eaa274385e5b532"]
WORKERS = 3
SCRIPTS = ["freeze020.py", "components020.py", "metrics020.py", "run020.py"]


def expand(row):
    ref, old, i, j = split(row)
    m = np.setdiff1d(np.arange(300), old)
    require(len(m)==200 and not set(old)&set(m) and len(set(old)|set(m))==300
            and set(i)<set(j) and set(j)|set(ref)==set(range(40)), "complement")
    return np.r_[row[:2], ref, m, i, j]


def check_plan(plan, pin):
    require(plan.shape==(200,247) and sha(plan)==pin, "plan020")


def frozen(create=False):
    task = ROOT/"reports/020/TASK.md"
    verify(task if task.exists() else ROOT/"CODEX_NEXT.md", TASK)
    folder = ROOT/"reports/019"
    verify(folder/"checks.json", CHECK)
    verify(folder/"repeat.csv", OLD)
    previous = json.loads((folder/"checks.json").read_bytes())
    for group, path in (("scripts", ROOT/"tools"), ("csv_sha256", folder)):
        for file, pin in previous[group].items():
            verify(path/file, pin)
    old, original = prev.frozen()
    require(old==previous["frozen"] and digest(prev.LOCK)==previous["lock_sha256"], "019 lock")
    if create:
        require(prev.audit(original, prev.validate())==previous["historical_audit"], "history")
    plans = []
    hits = np.zeros((2,40,300), dtype=bool)
    for s in range(2):
        plan = np.asarray([expand(row) for row in original[s]], dtype="<i8")
        check_plan(plan, PINS[s])
        for b, row in enumerate(plan):
            require(tuple(row[:2])==(s,b), "row")
            for pos, seeds in enumerate((row[222:227], row[227:])):
                hits[pos][np.ix_(seeds, row[22:222])] = True
        plans.append(plan)
    require(old["environment"]["workers"]==WORKERS, "workers")
    lock = dict(task_sha256=TASK, checks019=CHECK, repeat019=OLD, lock019=previous["lock_sha256"],
        source=old["source"], data=old["data"], files=old["files"], environment=old["environment"],
        bank=old["bank"], inputs=previous["inputs"], plan_sha256=PINS, plan019=old["plan_sha256"],
        distinct=[int(v.sum()) for v in (*hits, hits.any(0))],
        scripts={name:digest(ROOT/"tools"/name) for name in SCRIPTS},
        budget=dict(training=0, attribution=0, downloads=0, S5=400, S20=400, T5=400, T20=400),
        setting="m=200 complement sorted, r=5 I or 20 J, nested stacked float64 CLIP=2 Q=2000 unit 0",
        beta="t=lambda/r. (.5*t+.75*t*t)/(m-1)+.75*t*t/(m*(r-1)). H m=200, G m=100 same t",
        rule="S only both streams 200 valid pairs, g=mean5/mean20-1, gC>0, abs(gH)<min(abs(gC),abs(gG))",
        failure="missing or abs(mean20)<=1e-12 for primary terms incomplete, otherwise any failure stop",
        invalid="retain rows. negative/nonfinite lambda or nonfinite output invalid. common valid pairs per gap",
        details="abs(d)<1e-12 omitted, other negatives kept. fallback abs(rho)<=1e-12. error ties <=1e-12",
        order="verify all predictions then seal decision before joining R. sample SD, strict signs, leave same b out")
    if create:
        OUT.mkdir(parents=True, exist_ok=True)
        require(not LOCK.exists() and not (OUT/"lock.sha256").exists(), "existing")
        save(LOCK, lock)
        (OUT/"lock.sha256").write_text(digest(LOCK), encoding="ascii")
    verify(LOCK, (OUT/"lock.sha256").read_text(encoding="ascii"))
    require(lock==json.loads(LOCK.read_bytes()), "lock drift")
    print("020 frozen", digest(LOCK), lock["distinct"], flush=True)
    return lock, plans


if __name__ == "__main__":
    frozen(True)
