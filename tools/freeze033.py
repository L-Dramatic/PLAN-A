"""033 物理行排列、输入、事前锁与分库验收。"""
import json
import os
import platform
import scipy
from freeze030 import ROOT,CONFIG,B,CHUNK,Q,CODE,DATA,check,digest,confirm,seal,save,sha
import freeze028
import freeze030

OUT = ROOT/"runs/report033"
BANKS = dict(cifar10=freeze028,qnli=freeze030)
SIZE = dict(cifar10=(40,300),qnli=(20,400))
UNITS = [2,3,4,5]
KS = (100,500,2000)
PIN = dict(cifar10="d72e696483af9a3f6f2e0980e8fe6fb5e4d6947e1674389cf2ace16ca794a203",
           qnli="84124dc3026fb5a162c79b983df219fddee5302a967a677c81ccdae29bcf6d26")
TASK = "af1eae93ee56513e7b5b7abd26c2a3e18531f3435adbad117fd68a139d05e396"
HISTORY = {
    "reports/032/TASK.md": "6ee67a0b551ebd49177a347614a17e4dca248030e07d4dfc92fd772286461f4c",
    "reports/032/repeat.csv": "cc80e678dc0bf2fe8fbafc86c5c7c305c2291b578910c1c22e27ee8acd1012dc",
    "reports/032/panels.csv": "3f6b7a3c162b4cbb0c9f7f21d5b7e8e37ce57aa9cf9ef73ab1f1bb00bee058eb",
    "reports/032/summary.csv": "266fcbb8ee4b828fcc4f700d1b705d7b71d8c60a42f1057af179408d6f0c9653",
    "reports/032/comparison.csv": "475f013902717d467c8d25d04dae84082f80377695ea5bcc990c3ab0def10765",
    "reports/032/forecast.json": "33952e96805a66ad5c1b406e8e7c669096e3eeb154255346f1e50f2769a192a7",
    "reports/032/checks.json": "74f32c0233d71a48582a24d9765bd449c99a38be2854a367d09cb8b1d65f4fc7",
    "tools/predict032.py": "8647ac261467a8d74027ee5227e62c99c812c46226f4bbb99c9bfec5b459eed1",
    "tools/freeze032.py": "ff1c7bedf18843691220f8ed596a5f1b00264bb3273330d14fe761b7035f28f5"
}
FILES = {
    "runs/report015/cifar10/pool.npz": "28f4eabb9fca617ec9d45bd32fd3e95d8217acb66ec1df2ee555096fb1b620b1",
    "runs/report016/pool_tda_trak10.npz": "f7ad32146e22b06c07af39d33944c6dc2e15ac3c5fd3754920cf5296943dd49c",
    "runs/report023/qnli/pool.npz": "28af92131ebbbe4f6de719785944b018ef009e56266f849c730cd49e8fb96502",
    "runs/report023/qnli/pool_tda_trak5.npz": "94bd4d098131d29f3fb472bc567bd05de21ab1047cfa0e4c906a879c11cd81dd"
}

from hashlib import sha256
import numpy as np

def plans33(R,M):
    h=sha256()
    for b in range(2048):
        mask=np.random.default_rng([33,R,b,0]).permutation(M)
        ids=np.broadcast_to(np.arange(R,dtype=np.int64),(M,R)).copy()
        ix=np.random.default_rng([33,R,b,1]).permuted(ids,axis=1)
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
        check(used.sum()==500 and not (used & ~reserved).any(),"candidate overlap")
        candidate.append(used)
    a,b = candidate
    check((a&b).sum()==200 and (a|b).sum()==800 and reserved.sum()==M*5,"paired counts")
    return [500,500,200,800,int((~reserved).sum()),0,0]


def get_plan(bank):
    R,M = SIZE[bank]
    data = np.empty((B,1+6*M),dtype="<i8")
    ends = {}
    for b,mask,ix,h in plans33(R,M):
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
    return {p.name:digest(p) for p in (ROOT/"tools").glob("*033.py") if p.name!="summarize033.py"}


def read(name):
    return json.loads((OUT/name).read_bytes())


def frozen(create=False):
    task = ROOT/"reports/033/TASK.md"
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
        files = dict(list(FILES.items())[2*j:2*j+2])
        for path,h in files.items():
            check(mod.FILES[path[5:]]==h,"manifest")
        ok = all((ROOT/p).is_file() and digest(ROOT/p)==h for p,h in files.items())
        specs[bank] = dict(stamp=stamps[bank],files=files,source=src,units=UNITS,
            model=model,method=list(mod.UNITS["P"]),plan=PIN[bank],dimensions=[*SIZE[bank],Q],
            status="ready" if ok else "incomplete")
    lock = dict(task=TASK,history=HISTORY,scripts=scripts(),tests=seal(tests),code=CODE,data=DATA,
        dependencies={k:digest(ROOT/"tools"/k) for k in ["freeze028.py","freeze030.py"]},
        environment=env,inputs=specs,appendix=digest(OUT/"history.txt"),
        budget=dict(B=B,Q=Q,config=CONFIG,reads=500,chunk=CHUNK,draws=2*2*B,
                    units=UNITS,ks=list(KS),training=0,attribution=0,downloads=0,paid=0),
        sampling="mask permutation, ix physical j; A first 250 x 2, B first 100 x 5; intersection 200 union 800. all M reserve first 5",
        phases="seal all U (1/r) and F (1/r-1/R) on same observations before H (remaining R-5), G (all R), tau (uncorrected mean). verify before evaluation",
        rule="CIFAR U/H k500 only. d_b=unit mean risk A minus B, analytic risk of k query mean. missing incomplete else upper<0 A, lower>0 B stop L/N improvement, else insufficient. +/-3 sample MCSE",
        diagnostics="both banks U/H k100,500,2000. k500 UH->UG->Utau->Ftau changes and reference identities. H minus off via centered products, no off SE. 64 block and 4 unit omissions. pause generalization on UG or off opposite or zero, or decision change",
        failure="affected bank incomplete, no substitution, no redraw, no truncation. endpoint max 1e-11",
        prior="032 same units 2-5 and banks known, k500 selected after 031. CIFAR W B, L N A; QNLI all A; appendix known, 033 new plans verified, no new score seen")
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
    check(spec["status"]=="ready","bank unavailable")
    yp,pp = spec["files"]
    for p,h in spec["files"].items():
        check(digest(ROOT/p)==h,"input drift")
    pool = load_pool(ROOT/yp)
    y = pool.margins
    sub = subsets_digest(pool.subsets)
    check(pool.dataset==bank and pool.seed_mode=="nested" and bank_stamp(pool)==spec["stamp"]
          and list(y.shape)==spec["dimensions"] and y.dtype==np.float64 and np.isfinite(y).all(),"bank")
    tda = load_pool_tda(ROOT/pp)
    unit = [tda.method,tda.inner,tda.e_features,tda.R_tda]
    check(unit==spec["method"] and tda.dataset==bank and sub==tda.subsets_sha16
          and np.array_equal(pool.train_idx,tda.train_idx) and np.array_equal(pool.query_idx,tda.query_idx)
          and tda.g.shape==(unit[-1],*y.shape[1:]) and tda.g.dtype==np.float64,"TRAK")
    y.setflags(write=False)
    xs = {}
    for u in UNITS:
        x = predictions_tda(pool,tda,[u])
        check(x.shape==(tda.M,tda.Q)==y.shape[1:] and x.dtype==np.float64 and np.isfinite(x).all()
              and np.array_equal(x,tda.g[u]),"member "+str(u))
        xs[u] = x.copy()
        xs[u].setflags(write=False)
    receipt = dict(lock=seal(lock),units=UNITS,method=unit,nested=True,matched=True,finite=True,dtype="float64",
                   subset_sha16=sub,bank=bank)
    confirm(OUT/(bank+".json"),receipt)
    return np.stack(list(xs.values())),y,receipt


if __name__=="__main__":
    print(seal(frozen(True)),PIN)
