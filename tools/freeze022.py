"""022 输入历史、嵌套面板及预算冻结。只验证 TRAK-10 和输出库。"""
import json
import os
import platform

import numpy as np
import scipy

import freeze021 as prev
from freeze021 import POOL, ROOT, digest, require, save, setup, sha, verify

OUT = ROOT/"runs/report022"
LOCK = OUT/"lock.json"
TDA = ROOT/"runs/report016/pool_tda_trak10.npz"
TASK = "037a92b3b9bd977b0fdf56819c838ccef1d4f635054a6e84e03ef8694003f6ab"
HISTORY = {
    "021/TASK.md":"95a57cded4655e90d0fa3133802f247432bfa09a3f4345e4a62d9305b44a2f77",
    "021/checks.json":"71cd1dcfa285ab2c440dd070b36292b0deb3a4ac6f16191b45cf082de6c0b025",
    "021/repeat.csv":"916fd3084755d7c847e4bd0cb458b48e627995acae35cdf0d6f64aef2f460836",
    "020/checks.json":"c2127ca92b3dc858759c9b33d8844f8d2436c86b5a593d8215011ba4d7785d5f",
    "020/repeat.csv":"06b54c96e77ee4d20a617ab49e34bf8118aba77f5d66881438a48545ef1c8146"}
PINS = ["93d33c5cb42ca98ccbded3903c3abdca2df5b147cbdfa83c32fdd156db3f21d4",
        "9b62e507b43635464ace903020699791d4bdafd1b33574891153ae5a1d18266d"]
WORKERS = 3
PANELS = ("M","L","Rhalf")
BLOCKS = ("I","B1","B2","B3")
GROUPS = (*BLOCKS,"J")
STAGES = [(p,g) for p in PANELS for g in GROUPS]
NEW = [(p,g) for p,g in STAGES if p!="M" or g not in ("I","J")]
KEYS = [(s,b) for s in range(2) for b in range(200)]


def expand(original):
    a,b = map(int,original[:2])
    m,_ = prev.split(original)
    halves = np.sort(np.random.default_rng([22,17,a,b]).permutation(m).reshape(2,100),axis=1)
    return np.r_[original,halves.ravel()]


def split(row):
    m,groups = prev.split(row[:267])
    return dict(M=m,L=row[267:367],Rhalf=row[367:467]),{k:groups[k] for k in GROUPS}


def validate(row,original):
    require(len(row)==467 and np.array_equal(row[:267],original),"original key")
    panels,g = split(row)
    require(np.array_equal(np.sort(row[267:]),panels["M"]) and
            all(np.all(np.diff(x)>0) for x in panels.values()),"halves")
    require(np.array_equal(row,expand(original)),"half assignment")
    require(np.array_equal(np.sort(np.concatenate([g[k] for k in BLOCKS])),g["J"]) and
            np.array_equal(np.sort(np.r_[row[2:22],g["J"]]),np.arange(40)),"J")
    # 按副本行和子集二维计数，四条路径都要在同一位置恰好出现一次。
    target = np.zeros((40,300),dtype=np.int8)
    target[np.ix_(g["J"],panels["M"])] = 1
    for names in (("M",),("L","Rhalf")):
        for labels in (BLOCKS,("J",)):
            hits = np.zeros_like(target)
            for p in names:
                for k in labels:
                    hits[np.ix_(g[k],panels[p])] += 1
            require(np.array_equal(hits,target) and int(hits.sum())==4000,"coverage")


def history():
    for f,pin in HISTORY.items():
        verify(ROOT/"reports"/f,pin)
    old = {}
    for tag in ("020","021"):
        folder = ROOT/"reports"/tag
        c = old[tag] = json.loads((folder/"checks.json").read_bytes())
        lock = ROOT/"runs"/("report"+tag)/"lock.json"
        verify(lock,c["lock_sha256"])
        require(json.loads(lock.read_bytes())==c["frozen"],"historical lock")
        for group,path in ((c["csv_sha256"],folder),(c["frozen"]["scripts"],ROOT/"tools"),
                           (c.get("scripts",{}),ROOT/"tools"),(c["frozen"].get("dependencies",{}),ROOT/"tools")):
            for name,pin in group.items():
                verify(path/name,pin)
    return old


def frozen(create=False):
    task = ROOT/"reports/022/TASK.md"
    verify(task if task.exists() else ROOT/"CODEX_NEXT.md",TASK)
    prior = history()
    old = prior["020"]["frozen"]
    for f in (POOL,TDA):
        verify(f,old["files"][f.name])
    meta,raw = setup()
    require(meta["bank"]==old["bank"] and meta["code"]==old["source"] and meta["url"]==old["data"],"metadata")
    base = prev.plans(raw,old["plan_sha256"])[0]
    plans = []
    used = np.zeros((3,40,300),dtype=bool)
    for a in range(2):
        require(sha(base[a])==prior["021"]["frozen"]["plan_sha256"][a],"021")
        plan = np.asarray([expand(x) for x in base[a]],dtype="<i8")
        require(plan.shape==(200,467) and sha(plan)==PINS[a],"022")
        for b,row in enumerate(plan):
            validate(row,base[a][b])
            panels,g = split(row)
            for p,k in NEW:
                used[PANELS.index(p)][np.ix_(g[k],panels[p])] = True
        plan.setflags(write=False)
        plans.append(plan)
    scripts = {p.name:digest(p) for p in (ROOT/"tools").glob("*022.py")}
    deps = dict(prior["021"]["frozen"]["dependencies"],**prior["021"]["frozen"]["scripts"])
    lock = dict(task_sha256=TASK,history=HISTORY,locks={k:c["lock_sha256"] for k,c in prior.items()},
        source=meta["code"],data=meta["url"],bank=meta["bank"],unit=old["inputs"]["T"],
        scripts=scripts,dependencies=deps,inputs={f.name:old["files"][f.name] for f in (POOL,TDA)},
        plan021=prior["021"]["frozen"]["plan_sha256"],plan_sha256=PINS,
        distinct_new=[int(x.sum()) for x in (*used,used.any(0))],
        environment=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
            platform=platform.system(),device="CPU",workers=WORKERS,
            threads=[os.getenv(k) for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")]),
        budget=dict(training=0,attribution=0,downloads=0,paid=0,M=1200,L=2000,Rhalf=2000,reused=800),
        design="TRAK-10 unit 0 only. float64 nested stacked CLIP=2 Q=2000. 4 paths each 4000 cells exactly once",
        rule="C only, g=100*(mean B/mean P - 1). both streams g200>0, g100-1.5*g200>0, 2.5*g200-g100>0",
        failure="any nonpositive stops. missing C, n!=200, nonfinite or abs(den)<=1e-12 incomplete. no replacements",
        order="scores first, half means then b means then ratio. seal predictions, primary and leave before R",
        diagnostics="strict signs, sample SD, linear q05 q25 q50 q75 q95. clean all slices floor=clip=0",
        invalid="fieldwise, ratio NA abs(g200)<=1e-12, no rescue by auxiliaries. conflicting hashes halt")
    if create:
        OUT.mkdir(parents=True,exist_ok=True)
        require(not LOCK.exists() and not (OUT/"lock.sha256").exists(),"existing")
        save(LOCK,lock)
        (OUT/"lock.sha256").write_text(digest(LOCK),encoding="ascii")
    verify(LOCK,(OUT/"lock.sha256").read_text(encoding="ascii"))
    require(json.loads(LOCK.read_bytes())==lock,"lock drift")
    print("022 verified",digest(LOCK),lock["distinct_new"],flush=True)
    return lock,plans


if __name__=="__main__":
    frozen(True)
