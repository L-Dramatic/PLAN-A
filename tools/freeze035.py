"""035 物理行排列、输入、事前锁与分库验收。"""
import json
import os
import platform
import scipy
from freeze030 import ROOT,B,CHUNK,Q,CODE,DATA,check,digest,confirm,seal,save,sha
import freeze028
import freeze030

OUT = ROOT/"runs/report035"
BANKS = dict(cifar10=freeze028,qnli=freeze030)
SIZE = dict(cifar10=(40,300),qnli=(20,400))
CONFIG = dict(A400=[200,2],A500=[250,2],M3=[166,3],M4=[125,4],B500=[100,5])
UNITS = [10,11,12,13]
KS = (500,2000)
PIN = dict(cifar10="b96ed58cd792a90971dd50d1013ceb8690e3f2f52b9ad2ac12dbb1982b08227f",
           qnli="a006ed04171339303c9949a5c5f7b786df1fe7a625aaa517f9b9257b512e2d56")
TASK = "bce4fb629381e66fe87c57699112022f93c083cd363a996deada41d260490b5c"
HISTORY = {
    "reports/034/TASK.md": "47b5c6a6fec5bfc35156f0aae62417fd6b0767b2fbd7ef8740dad6522c407ce1",
    "reports/034/checks.json": "41be9ff3caad86aaac4ef62dfc05692747274f095eaec6b8c9b384b8e8793f7c",
    "reports/034/repeat.csv": "25f51682c3083103fbad4133a0104afc8ab5cd232e80e1bfb20d9073d3aba8b0",
    "reports/034/summary.csv": "89573c2d86cc116901f709e30372be5151cc3943503517f35279df9da2e57377",
    "reports/034/mechanism.csv": "94786954acedd8fe1f2a27d571f77e54dfd1f337820936d3d6751d7b2d33b140",
    "tools/freeze034.py": "a035fbae800da793f76d978f10135214b04b1368a148dc0751c55d3b2bca9a7c",
    "tools/predict034.py": "f9f14cc3fd91f0b6623dd6e92c13abc18ae878f0c8e6fca2c24b78316539569b",
    "tools/score034.py": "48d74b8c4e2ce36606da0c3dc66ed4c9ccb986b1012917c9dc7df916f6b2e6ef",
    "tools/reference034.py": "91e38977b1f0eb4fb68e9b98e40628cd42fba914e28f0feb9e6bb186b3c91092",
    "tools/metrics034.py": "512d9b3d990f59f414c8911ed31cd7e08b95113376c4d7e7435c909d31534406"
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

def plans35(R,M):
    h=sha256()
    for b in range(2048):
        mask=np.random.default_rng([35,R,b,0]).permutation(M)
        ids=np.broadcast_to(np.arange(R,dtype=np.int64),(M,R)).copy()
        ix=np.random.default_rng([35,R,b,1]).permuted(ids,axis=1)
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
    check(counts==[400,500,498,500,500] and not (candidate[0]&~candidate[1]).any(),"budget")
    overlaps = []
    for i,(m,r) in enumerate(CONFIG.values()):
        for j,(p,s) in enumerate(list(CONFIG.values())[:i]):
            size = int((candidate[i]&candidate[j]).sum())
            check(size==min(m,p)*min(r,s),"paired counts")
            overlaps.append(size)
    union = np.logical_or.reduce(candidate)
    check(union.sum()==891 and reserved.sum()==M*5 and not (union & ~reserved).any(),"union")
    return counts+overlaps+[891,int((~reserved).sum()),0]


def get_plan(bank):
    R,M = SIZE[bank]
    data = np.empty((B,1+6*M),dtype="<i8")
    ends = {}
    for b,mask,ix,h in plans35(R,M):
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
    return {p.name:digest(p) for p in (ROOT/"tools").glob("*035.py") if p.name!="summarize035.py"}


def read(name):
    return json.loads((OUT/name).read_bytes())


def frozen(create=False):
    task = ROOT/"reports/035/TASK.md"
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
        budget=dict(B=B,Q=Q,config=CONFIG,reads=[400,500,498,500,500],chunk=CHUNK,draws=2*5*B,
                    units=UNITS,ks=list(KS),training=0,attribution=0,downloads=0,paid=0),
        sampling="35,R,b,0/1 mask permutation and ix physical j. use first m rows and first r copies. intersections min(m)*min(r), union 891. reserve first five on all M rows",
        phases="seal U strict F K19 for all arms before H remaining R-5 cap 2. verify before evaluation",
        rule="CIFAR TRAK10 k2000 C(A400)-U(B500) only. C=(1-.10*f)t. four unit MSE then paired d +/-3 sample MCSE. upper<0 save 100 and improve, lower>0 harm else insufficient. critical failure incomplete",
        diagnostics="64 block and 4 unit omissions primary only. grid requires upper<0 vs each of four higher U. compare higher C, same arm vs U P99 K19 Step (only Q, .99t if f>=.05). Step(A400) vs U(B500). exact three MSE terms. k500 exact query moments. Q bias and variance, off and mean f, descriptive eta after table. Q all 16 unit pairs then method pairs equal, compare C vs U and P99, check signs",
        failure="missing method incomplete, retain available pairs. no substitution, redraw or truncation. endpoint counts exact and max error 1e-11",
        prior="034 units 6-9 A500 CIFAR C improved RMSE 39.9469%, Step explains 99.46% MSE gain. P S E gap RMSE improved 4.14884%. QNLI f=0. same banks, units 10-13 and new streams, no new scores seen")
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
