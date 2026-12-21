"""034 物理行排列、输入、事前锁与分库验收。"""
import json
import os
import platform
import scipy
from freeze030 import ROOT,CONFIG,B,CHUNK,Q,CODE,DATA,check,digest,confirm,seal,save,sha
import freeze028
import freeze030

OUT = ROOT/"runs/report034"
BANKS = dict(cifar10=freeze028,qnli=freeze030)
SIZE = dict(cifar10=(40,300),qnli=(20,400))
UNITS = [6,7,8,9]
KS = (500,2000)
PIN = dict(cifar10="8dbb251a2c83a90acce5f56541c8bf4e194c44031f275810148e6b2973f3ae3b",
           qnli="21ef7db15992ecea18d4fa387c5022ece3d8e1090b2250c0e3b4cd28cdb9cd3e")
TASK = "47b5c6a6fec5bfc35156f0aae62417fd6b0767b2fbd7ef8740dad6522c407ce1"
HISTORY = {
    "reports/033/TASK.md": "af1eae93ee56513e7b5b7abd26c2a3e18531f3435adbad117fd68a139d05e396",
    "reports/033/checks.json": "20f7e0c327a638b3a65850781d148d7e2e22145c267c08ad188d930d2f533d7e",
    "reports/033/repeat.csv": "cec9371932b0f576509a84540e7430331a209186c73e1143059cac35b9a773ed",
    "reports/033/summary.csv": "8087de2832a81410c809f547a86446933ff2fc299fa32f534242f82cb6b5c9b4",
    "tools/freeze033.py": "e8707dd609139267b10bab05bc367cb40179a9ad8ff482a2aacd367caa2f4ae8",
    "tools/predict033.py": "2c1c53a5973c177ece6ef6fab48892a25f13ed6295493c23263fb93ea3975592",
    "tools/score033.py": "8ba853f82008ea7f06915c8cb9a763e8e5b8ffa3a3e9e932a271feaff95e9ab8",
    "tools/reference033.py": "b6ca1f15316b8b3ef3e47684257fd8f00d991397092b2dc51ae6c9460baf6a23"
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

def plans34(R,M):
    h=sha256()
    for b in range(2048):
        mask=np.random.default_rng([34,R,b,0]).permutation(M)
        ids=np.broadcast_to(np.arange(R,dtype=np.int64),(M,R)).copy()
        ix=np.random.default_rng([34,R,b,1]).permuted(ids,axis=1)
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
    for b,mask,ix,h in plans34(R,M):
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
    return {p.name:digest(p) for p in (ROOT/"tools").glob("*034.py") if p.name!="summarize034.py"}


def read(name):
    return json.loads((OUT/name).read_bytes())


def frozen(create=False):
    task = ROOT/"reports/034/TASK.md"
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
    lock = dict(files=FILES,eta=.10,scale=.99,step=.05,caps=[2,1.9],task=TASK,history=HISTORY,scripts=scripts(),tests=seal(tests),code=CODE,data=DATA,
        dependencies={k:digest(ROOT/"tools"/k) for k in ["freeze028.py","freeze030.py"]},
        environment=env,inputs=specs,appendix=digest(OUT/"history.txt"),
        budget=dict(B=B,Q=Q,config=CONFIG,reads=500,chunk=CHUNK,draws=2*2*B,
                    units=UNITS,ks=list(KS),training=0,attribution=0,downloads=0,paid=0),
        sampling="mask permutation, ix physical j; A first 250 x 2, B first 100 x 5; intersection 200 union 800. all M reserve first 5",
        phases="seal U F(strict) K19 for both arms before H (remaining R-5, cap 2). verify before evaluation",
        rule="CIFAR P A k2000 C-U only. C=(1-.10*f)t. average squared errors over four units per b then paired d +/- 3 sample MCSE. identical scores unchanged, upper<0 improve, lower>0 harm else insufficient. critical failure incomplete",
        diagnostics="64 block and 4 unit omissions main only. across both k paired UA-UB CA-UB CA-CB; reversal only UA loses and CA wins vs UB. same arm C vs P99 K19 Step and each vs U. Step only Q, P99 if f>=.05. k500 exact group moments. Q bias variance, quadratic and off and mean f point differences",
        failure="missing method incomplete, no substitution, redraw or truncation. endpoint counts exact max error 1e-11",
        prior="033 units 2-5 CIFAR UA lost vs UB at Q. post hoc C improved UA RMSE 39.00%, fixed 38.70%, QNLI f=0. 034 same banks, separate 6-9 and new streams, no new scores seen")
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
