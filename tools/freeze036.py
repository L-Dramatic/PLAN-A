"""036 物理行排列、输入、事前锁与分库验收。"""
import json
import os
import platform
import scipy
from freeze030 import ROOT,B,CHUNK,Q,CODE,DATA,check,digest,confirm,seal,save,sha
import freeze028
import freeze030

OUT = ROOT/"runs/report036"
BANKS = dict(cifar10=freeze028,qnli=freeze030)
SIZE = dict(cifar10=(40,300),qnli=(20,400))
CONFIG = {f"{m}x{r}":[m,r] for m in (40,100,160) for r in (2,3)}
UNITS = [14,15,16,17]
PIN = dict(cifar10="8c84f020ccaf4db52c3abd01737fa573f998e3c9f0844abf0c2351e6c65a7e16",
           qnli="317d0a4bea1b803dca2d51e7126dfd7b390ab3d6b56d2526971ac9a6829789e1")
TASK = "565759d5d120ce01e62efcf0b8242f1fff31b2ebc92ff2df8f2c2cc696d1dd2e"
HISTORY = {
    "reports/035/TASK.md": "bce4fb629381e66fe87c57699112022f93c083cd363a996deada41d260490b5c",
    "reports/035/checks.json": "3614b6a07f5808af6d1b18ed412151e8eae87ef7c015709c2cbbf306bd5784e3",
    "reports/035/summary.csv": "5df7c535285bf38b745cda63ddc11b55d6213386ef91c68864a29bca969acbc8",
    "reports/035/mechanism.csv": "00d3bdf890e3d65958ee70fb44ecfbfad2b7bbadcdf99f9d71a10275f4d9ecae",
    "reports/035/comparison.csv": "84e703c3873489a902fcdc83e2ec76acd06f726b23e40d90718a6ed209ba82d4",
    "reports/035/repeat_cifar10_A500.csv": "5efc720d5eff789bcbd1e000c98f93e30c577ef0e80b88c731c3bd08e0174b51",
    "tools/freeze035.py": "4d21b00046744324df1d6f61a39e3566115e4758f42b737144d2b9f667c2a55e",
    "tools/predict035.py": "a2b7492fc6f88c72b1f409775460387e869f729335f374e5d582729f1f6bcc9b",
    "tools/score035.py": "f39ea65617a12b5f0a02f9fb635e068293b70395e6d15b189fc9a699941863e6",
    "tools/reference035.py": "0a7d2d4db08278e1b5bad1669c0e5a8577480cc1b242fe8ba95a2d6c30e77156",
    "tools/metrics035.py": "250a34d462b690071950d9b6dbd855f3640647cd15c50d15c5e8958ab128c176"
}
FILES = {
    "runs/report015/cifar10/pool.npz": "28f4eabb9fca617ec9d45bd32fd3e95d8217acb66ec1df2ee555096fb1b620b1",
    "runs/report017/pool_tda_source_L3.npz": "eda5c100d21479c53153e96a52626a11e319b03822013dc6823e13b0e8eff9b2",
    "runs/report015/cifar10/pool_tda_ekfac.npz": "596cb9ceeb6aab0692d6a11db556c81f7008789af5ef181d6fd0e7a9afba83c3",
    "runs/report016/pool_tda_trak10.npz": "f7ad32146e22b06c07af39d33944c6dc2e15ac3c5fd3754920cf5296943dd49c",
    "runs/report023/qnli/pool.npz": "28af92131ebbbe4f6de719785944b018ef009e56266f849c730cd49e8fb96502",
    "runs/report023/qnli/pool_tda_trak5.npz": "94bd4d098131d29f3fb472bc567bd05de21ab1047cfa0e4c906a879c11cd81dd",
    "runs/report030/qnli/pool_tda_ekfac.npz": "b071423edf9c06bf62099d69126af1e75092c9a19511b2341c18497a0b8f3161",
    "runs/report030/qnli/pool_tda_tracin.npz": "adf89927909b119cd92e6ad25eb36ae024a44c0c3b2f99a69415b4a6dd1d3fd3"
}
ATTR = dict(cifar10=["S","E","P"],qnli=["P","E","Tn"])

from hashlib import sha256
import numpy as np

def plans36(R,M):
    h=sha256()
    for b in range(2048):
        mask=np.random.default_rng([36,R,b,0]).permutation(M)
        ids=np.broadcast_to(np.arange(R,dtype=np.int64),(M,R)).copy()
        ix=np.random.default_rng([36,R,b,1]).permuted(ids,axis=1)
        v=np.concatenate(([b],mask,ix[:,:5].ravel(order="C"))).astype("<i8")
        assert v.shape==(1+6*M,)
        h.update(v.tobytes(order="C"))
        yield b,mask,ix,h.hexdigest()


def structure(mask,t,R):
    M = len(mask)
    check(t.shape==(M,5) and np.array_equal(np.sort(mask),np.arange(M)) and
          t.min()>=0 and t.max()<R and (np.diff(np.sort(t,axis=1),axis=1)>0).all(),"physical rows")
    reserved = np.zeros((M,R),dtype=bool)
    np.put_along_axis(reserved,t,True,axis=1)
    candidate = []
    for m,r in CONFIG.values():
        used = np.zeros_like(reserved)
        j = mask[:m]
        used[j[:,None],t[j,:r]] = True
        check(used.sum()==m*r and not (used & ~reserved).any(),"candidate overlap")
        candidate.append(used)
    counts = [int(z.sum()) for z in candidate]
    check(counts==[80,120,200,300,320,480] and not (candidate[0]&~candidate[1]).any(),"budget")
    overlaps = []
    for i,(m,r) in enumerate(CONFIG.values()):
        for j,(p,s) in enumerate(list(CONFIG.values())[:i]):
            size = int((candidate[i]&candidate[j]).sum())
            check(size==min(m,p)*min(r,s),"paired counts")
            overlaps.append(size)
    union = np.logical_or.reduce(candidate)
    check(union.sum()==480 and reserved.sum()==M*5 and not (union & ~reserved).any(),"union")
    return counts+overlaps+[480,int((~reserved).sum()),0]


def get_plan(bank):
    R,M = SIZE[bank]
    data = np.empty((B,1+6*M),dtype="<i8")
    ends = {}
    for b,mask,ix,h in plans36(R,M):
        check((np.sort(ix,axis=1)==np.arange(R)).all(),"permutation")
        structure(mask,ix[:,:5],R)
        data[b] = np.concatenate(([b],mask,ix[:,:5].ravel()))
        if b in (0,B-1):
            ends[b] = (mask.copy(),ix.copy())
    check(sha(data)==h==PIN[bank],"plan")
    data.setflags(write=False)
    return data,ends


def unpack(row,M):
    return row[1:M+1],row[M+1:].reshape(M,5)


def scripts():
    return {p.name:digest(p) for p in (ROOT/"tools").glob("*036.py")}


def read(name):
    return json.loads((OUT/name).read_bytes())


def frozen(create=False):
    task = ROOT/"reports/036/TASK.md"
    check(digest(task if task.exists() else ROOT/"CODEX_NEXT.md")==TASK,"task")
    for p,h in HISTORY.items():
        check(digest(ROOT/p)==h,p)
    tests = read("tests.json")
    check(tests["scripts"]==scripts() and tests["passed"],"tests")
    env = dict(system=platform.system(),python=platform.python_version(),numpy=np.__version__,
               scipy=scipy.__version__,device="CPU",threads=[os.getenv(k) for k in
               ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")])
    check(env["numpy"]=="2.3.5" and env["threads"]==["1"]*3,"environment")


    specs = {}
    for j,(bank,mod) in enumerate(BANKS.items()):
        stamps,src = mod.upstream()
        check(mod.CODE==CODE and mod.DATA==DATA,"version")
        model = ("ResNet-9","BERT-base")[j]
        card = (mod.SRC/"docs/hf-dataset-card.md").read_text(encoding="utf8")
        check(any(line.startswith(bank+"/") and model in line for line in card.splitlines()),"model")
        if create:
            get_plan(bank)
        paths = dict(zip(["Y",*ATTR[bank]],list(FILES)[4*j:4*j+4],strict=True))
        ok = {}
        for key,path in paths.items():
            check(mod.FILES[path[5:]]==FILES[path],"manifest")
            ok[key] = (ROOT/path).is_file() and digest(ROOT/path)==FILES[path]
        specs[bank] = dict(stamp=stamps[bank],paths=paths,source=src,units=UNITS,
            model=model,methods={k:list(mod.UNITS[k]) for k in ATTR[bank]},plan=PIN[bank],
            dimensions=[*SIZE[bank],Q],available=ok)
    predicted = read("forecast.json")
    check(digest(OUT/"forecast.json")==seal(predicted)==read("forecast.sha256.json")["sha256"]==
          "5899d46f8e8108243476b7453cd82b324a4a7dac69f6caeb42fcacf8c8cbe8f8","forecast")
    theory = read("theory.json")
    check(max(theory["angular"],theory["integral"])<1e-9,"integration")
    lock = dict(forecast=seal(predicted),theory=seal(theory),files=FILES,caps=[2,1.9,2.25],
        task=TASK,history=HISTORY,scripts=scripts(),tests=seal(tests),code=CODE,data=DATA,
        dependencies={k:digest(ROOT/"tools"/k) for k in ["freeze028.py","freeze030.py"]},
        environment=env,inputs=specs,appendix=digest(OUT/"history.txt"),
        budget=dict(B=B,Q=Q,config=CONFIG,reads=[80,120,200,300,320,480],chunk=CHUNK,
                    draws=2*6*B,units=UNITS,ks=[2000],training=0,attribution=0,downloads=0,paid=0),
        sampling="36,R,b,0/1 mask and physical ix first m rows first r copies. min products, union 480. H excludes first 5 on every row",
        phases="seal all U K19 K225(40x2 only) C Step P99 GCal before separate H original cap2. reread before evaluation",
        rule="CIFAR P only. signed U-H unit average per b, mean +/-3 sample MCSE. 40x2 upper<0 and 40x3 lower>0 confirm, first lower>0 or second upper<0 refute, else insufficient. critical failure incomplete",
        diagnostics="paired difference, unit and block omissions. jackknife relative bias, six equal absolute pp errors vs zero/1%/0.1 predicted f. r2 m40 to 160. separate K225 intervention same signs. GCal clip(t/G) from own f vs U C Step P99 K19 K225, C vs U. square per unit then equal, paired +/-3 sample MCSE strict, identical unchanged. QNLI no forecast",
        failure="missing method incomplete. no redraw, no substitution. f endpoints or c outside (0,1) revert to t, integration failure is error. endpoint 1e-11",
        prior="035 A400 CIFAR beat UB500 by 18.3143%, Step by 20.4650% vs UB500. post hoc M3 relative bias rose while floor fell. new fixed units 14-17, same banks, unseen streams")
    path = OUT/"lock.json"
    if create:
        save(path,lock)
        save(OUT/"lock.sha256.json",dict(sha256=seal(lock)))
    check(digest(path)==seal(lock)==read("lock.sha256.json")["sha256"],"lock")
    return lock



def inputs(bank,lock):
    from _harness import bank_stamp
    from corrected_lds import load_pool,load_pool_tda,predictions_tda
    from corrected_lds.banks.artifacts import subsets_digest
    spec = lock["inputs"][bank]
    def verified(k):
        p = spec["paths"][k]
        check(spec["available"][k] and digest(ROOT/p)==FILES[p],"input drift "+k)
        return ROOT/p
    pool = load_pool(verified("Y"))
    y = pool.margins
    sub = subsets_digest(pool.subsets)
    check(pool.dataset==bank and pool.seed_mode=="nested" and bank_stamp(pool)==spec["stamp"]
          and list(y.shape)==spec["dimensions"] and y.dtype==np.float64 and np.isfinite(y).all(),"bank")
    y.setflags(write=False)
    def members(k):
        tda = load_pool_tda(verified(k))
        unit = [tda.method,tda.inner,tda.e_features,tda.R_tda]
        check(unit==spec["methods"][k] and tda.dataset==bank and sub==tda.subsets_sha16
              and np.array_equal(pool.train_idx,tda.train_idx) and np.array_equal(pool.query_idx,tda.query_idx)
              and tda.g.shape==(unit[-1],*y.shape[1:]) and tda.g.dtype==np.float64
              and np.isfinite(tda.g).all(),"metadata "+k)
        xs = []
        for u in UNITS:
            x = predictions_tda(pool,tda,[u])
            check(x.shape==(tda.M,tda.Q)==y.shape[1:] and x.dtype==np.float64 and np.isfinite(x).all()
                  and np.array_equal(x,tda.g[u]),"member "+str(u))
            xs.append(x.copy())
        return xs
    selected,failed = {},{}
    for k in ATTR[bank]:
        try:
            selected[k] = members(k)
        except (OSError,ValueError,AssertionError,IndexError,KeyError) as exc:
            failed[k] = type(exc).__name__
            print(bank,k,"incomplete",exc)
    receipt = dict(lock=seal(lock),units=UNITS,attrs=list(selected),failed=failed,nested=True,
                   matched=True,finite=True,dtype="float64",subset_sha16=sub,bank=bank)
    confirm(OUT/(bank+".json"),receipt)
    check(selected,"no available methods")
    xs = np.stack([x for group in selected.values() for x in group])
    xs.setflags(write=False)
    return xs,y,receipt


if __name__=="__main__":
    print(seal(frozen(True)),PIN)
