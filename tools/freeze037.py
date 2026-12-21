"""037 物理行排列、输入、事前锁与分库验收。"""
import json
import os
import platform
import scipy
from freeze030 import ROOT,B,CHUNK,Q,CODE,DATA,check,digest,confirm,seal,save,sha
import freeze028
import freeze030

OUT = ROOT/"runs/report037"
BANKS = dict(cifar10=freeze028,qnli=freeze030)
SIZE = dict(cifar10=(40,300),qnli=(20,400))
CONFIG = {f"{m}x{r}":[m,r] for m in (32,64,128) for r in (2,3)}
UNITS = dict(cifar10=[18,19,20,21],qnli=[18,19])
PIN = dict(cifar10="626896bb4294da14d3fea552bac43333a68a770de4bda2283a10ecb12443ddf4",
           qnli="be1e13947fdb1fd8028ffa0e189d8e53a651790eac00b06d56128ef6eff67a37")
TASK = "c708b3e3440f97633376d3548c9a0c21fd166187e6c5eb6a7f1e03732d6ade42"
HISTORY = {
    "reports/036/TASK.md": "565759d5d120ce01e62efcf0b8242f1fff31b2ebc92ff2df8f2c2cc696d1dd2e",
    "reports/036/checks.json": "417230a4030e440f5d389f6578e15a83961dbae853ba427c21e0b2c2b58197c9",
    "reports/036/forecast.json": "5899d46f8e8108243476b7453cd82b324a4a7dac69f6caeb42fcacf8c8cbe8f8",
    "reports/036/summary.csv": "7ddfc78a18954c5d38ec7cbb8a31411271592827a56a50a4d32fbb281e340415",
    "reports/036/comparison.csv": "4b43740bbb4b7f2a00f834df470db12a2e439e283d373edc61c096789a0b26e3",
    "reports/036/direction.csv": "28fa1a72bb22eb64cb714f5806937599ed93b9d7c2fbf7a76145aad22e5fa7ae",
    "tools/freeze036.py": "cb7be909230c90d4d8cd6dc66bc6d0ca7e8cf78638b57c57a7ed6c47655a63d2",
    "tools/score036.py": "915e3d6cb872417703428a791fd384bd6d4b64a6259372e0cec154da6e3c9b56",
    "tools/model036.py": "e4dd7c6c38f88f05d16ccb64c90f7a31d91737007fe17e69028076b8c9046021",
    "tools/predict036.py": "02f7db5de687c0ec01a613a56776b565c967c254fbe715003a9b06943600a82d",
    "tools/reference036.py": "ffd103cb46c190a245ca25baff70df70eb6d1f949f0c7cb4db96fe78fffca7c8",
    "tools/metrics036.py": "f014c49eabd4d464a06a7a1408242f24e173afe187361c73f24cf495297ffef1",
    "tools/score025.py": "6719f08d95ef9b07f26f369594b3d7006e2751af8094161788f4cc37cf466685"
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

def plans37(R,M):
    h=sha256()
    for b in range(2048):
        mask=np.random.default_rng([37,R,b,0]).permutation(M)
        ids=np.broadcast_to(np.arange(R,dtype=np.int64),(M,R)).copy()
        ix=np.random.default_rng([37,R,b,1]).permuted(ids,axis=1)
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
    check(counts==[64,96,128,192,256,384] and not (candidate[0]&~candidate[1]).any(),"budget")
    overlaps = []
    for i,(m,r) in enumerate(CONFIG.values()):
        for j,(p,s) in enumerate(list(CONFIG.values())[:i]):
            size = int((candidate[i]&candidate[j]).sum())
            check(size==min(m,p)*min(r,s),"paired counts")
            overlaps.append(size)
    union = np.logical_or.reduce(candidate)
    check(union.sum()==384 and reserved.sum()==M*5 and not (union & ~reserved).any(),"union")
    return counts+overlaps+[384,int((~reserved).sum()),0]


def get_plan(bank):
    R,M = SIZE[bank]
    data = np.empty((B,1+6*M),dtype="<i8")
    ends = {}
    for b,mask,ix,h in plans37(R,M):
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
    return {p.name:digest(p) for p in (ROOT/"tools").glob("*037.py")}


def read(name):
    return json.loads((OUT/name).read_bytes())


def frozen(create=False):
    task = ROOT/"reports/037/TASK.md"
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
        specs[bank] = dict(stamp=stamps[bank],paths=paths,source=src,units=UNITS[bank],
            model=model,methods={k:list(mod.UNITS[k]) for k in ATTR[bank]},plan=PIN[bank],
            dimensions=[*SIZE[bank],Q],available=ok)
    predicted = read("forecast.json")
    check(digest(OUT/"forecast.json")==seal(predicted)==read("forecast.sha256.json")["sha256"]==
          "562356ab5b990dc1a495054c577b80b84fd62b60706971e44fbb9b33f9acd0ad","forecast")
    theory = read("theory.json")
    check(max(theory["angular"],theory["integral"])<1e-9,"integration")
    lock = dict(forecast=seal(predicted),theory=seal(theory),files=FILES,caps=[2],
        initial_lock="37e040ae96976316fc87d6dc72da9655e8d2c2979331b4d8838f1b73a0d3a812",
        repair="b=0 audit stopped before first block on both banks. Absolute A differences 0.03125 and 256. Direct loops in row order, H sums in replica order. Same plans, formulas, tolerances, rules.",
        task=TASK,history=HISTORY,scripts=scripts(),tests=seal(tests),code=CODE,data=DATA,
        dependencies={k:digest(ROOT/"tools"/k) for k in ["freeze028.py","freeze030.py","audit036.py"]},
        environment=env,inputs=specs,appendix=digest(OUT/"history.txt"),
        budget=dict(B=B,Q=Q,config=CONFIG,reads=[64,96,128,192,256,384],chunk=CHUNK,
                    draws=2*6*B,units=UNITS,ks=[2000],training=0,attribution=0,downloads=0,paid=0),
        sampling="37,R,b,0/1 mask, physical rows prefix, min products union 384. H excludes first 5 every row",
        phases="seal U C Step P99 GCal Fmean T_F T_J Cal1 Cal3 before H original cap2. reread then pair",
        rule="Only CIFAR P U 64x3 minus 64x2 loss. square U-H per unit, equal mean then across b. +/-3 sample MCSE. lower>0 confirm, upper<0 refute, else insufficient, critical failures incomplete",
        diagnostics="all m rules r3-r2, paired GCal vs U difference in differences. compare 64x3 vs U2 U3 P99_3. same config vs U and Cal3 vs all. QNLI P 32x2 Cal3 vs U predicted better. left minus right, strict 3MCSE, identical unchanged. primary block and unit omissions. bias2, variance, covariance, constant H shift. P only relative bias jackknife by b, L N D S zero MAE pp equal configs and banks",
        failure="no redraw or substitution. missing incomplete. GCal endpoints or invalid c return U, Cal1/3 finite chat outside [0,1) return U. endpoints 1e-11, integrated 1e-9",
        prior="036 formal bias reversal. 036 re-pairing exploratory. no new training bank")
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
        check(max(UNITS[bank])<unit[-1],"units")
        for u in UNITS[bank]:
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
    receipt = dict(lock=seal(lock),units=UNITS[bank],attrs=list(selected),failed=failed,nested=True,
                   matched=True,finite=True,dtype="float64",subset_sha16=sub,bank=bank)
    confirm(OUT/(bank+".json"),receipt)
    check(selected,"no available methods")
    xs = np.stack([x for group in selected.values() for x in group])
    xs.setflags(write=False)
    return xs,y,receipt


if __name__=="__main__":
    print(seal(frozen(True)),PIN)
