"""039 物理行排列、输入、事前锁与分库验收。"""
import json
import os
import platform
import scipy
from freeze030 import ROOT,Q,CODE,DATA,check,digest,confirm,seal,save,sha
import freeze028
import freeze030

import subprocess
B,CHUNK=512,16
OUT = ROOT/"runs/report039"
BANKS = dict(cifar10=freeze028,qnli=freeze030)
SIZE = dict(cifar10=(40,300),qnli=(20,400))
CONFIG = {f"{m}x{r}":[m,r] for m in (32,64) for r in (2,3)}
UNITS = dict(cifar10=[24,25],qnli=[18,19])
PIN = dict(cifar10="01e6957e734f62fd988409ffd4216d52cce3f965e32a760576c92fafc67b7f25",
           qnli="fbc16c7f76a52ee822e86809c80fccab51dec9a51574659a405b8986855c2227")
PREFIX = dict(cifar10="78f72794451b663badee10efc26e5a8b0b3b855f07f33ce199ea14dec105a262",
              qnli="80c7f5ca34eeb6f4bf7ea7a1f92564ff62823cb3e38614a816910a08b1abd547")
TASK = "77d3769e687d9c7ffaa66ce50cdf1e8863b6bc6fd660e3d5a1fa3d96343742ef"
HISTORY = {
    "reports/038/TASK.md": "2dcc9ceea13396555a91883b85bb3a1a4157c03a96ab0442fc027321d1b38b29",
    "reports/038/checks.json": "6ff547e6eaeb7bd88f68e5b83750ad5d20d352d6cc2543b4f987aea40899f1ba",
    "reports/038/components.csv": "69deb78c1452c56a152e0ebc0024e855c5c7b382e3b6a3418409d9c6845b5828",
    "reports/038/replica.csv": "709d5d24eec8ea170149f47dc224ea980c0622f1604598b7be787dd8e350b876",
    "reports/038/summary.csv": "e49d43448381f130d131a7becb4ecb5d56a67d5f7485a1f13b46b1352992ae45",
    "reports/038/repeat.csv": "22ddcc0a9bd978eee9fcd716059919a95a6d2e2be7aad21095a0e939a79f30af",
    "reports/038/reference.csv": "e1f7dded64c5eaee8b0cb9b964b40f8bac5e64c2e103d238b049ed9e0f94286b",
    "reports/037/gains.csv": "4f16884e0e8223cd90082c4a953cfae8eeb73b5739c5f41b4b6569b30110736e",
    "tools/freeze038.py": "dad3af56d698e7223d9474f65b38ceafd4befaab9531f3cd91bace99fa5fdad8",
    "tools/rank038.py": "866509ca3cdba7c2ef77010968cd1eeae28aa95fb6a285103b9e3cdfd3286058",
    "tools/model038.py": "c3124a345f0719515c971cab3b613a7f49fc9f64b1bf5c6a88c3cc8790f58cc0",
    "tools/score038.py": "73ddc8a1f1459788401e770c7165501796ac1b43a6a138a5282d242d12097673",
    "tools/reference038.py": "57c54466c2761fd2cabab2b7f687514618b8d0809c314ef077541f4bfaf267b0",
    "tools/predict038.py": "50c5e65051647079f58359c1c57cd45d01885dcf55360a5969680b950032579c",
    "tools/metrics038.py": "a122606ea0551b4f7e169ae5190e5e3eb670ede79126e241b4555dd6f261844a",
    "tools/model037.py": "91a18a8d5dd8663895a884a83522d50b0943e1e066479a5ece69302581e2e3e5",
    "tools/audit037.py": "7757810f450ad046236ca9989308265b671854eb78614c8a6b8b9737f220c72b",
    "tools/rank038.cpp": "b6c8cc56143d60c053834f6f5ffb0f5fc778a16120ed08a8540bfd79feee4585"
}
VENDOR = {
    "vendor/corrected-lds015/src/corrected_lds/rank_debias.py": "958584127e5ec8edb608c22ec5abdf6a24f646729276fd5b76e641bb7477bc99",
    "vendor/corrected-lds015/src/corrected_lds/estimator.py": "0990c0e0a110f1295f73530d34f5725a102025cc49fd4d6f87337abbe4e4def3",
    "vendor/corrected-lds015/src/corrected_lds/evaluate.py": "1daa130792e84a1467857e9512eafb5bef7b13b7b567b8ecf4ded433697d653f",
    "vendor/corrected-lds015/paper/_rmse_corrected.py": "d231a8fc259a85af46fd82b9b7c79b41826368a73a41546aaecf51c64ccb506e"
}
FILES = {
    "runs/report015/cifar10/pool.npz": "28f4eabb9fca617ec9d45bd32fd3e95d8217acb66ec1df2ee555096fb1b620b1",
    "runs/report015/cifar10/pool_tda_ekfac.npz": "596cb9ceeb6aab0692d6a11db556c81f7008789af5ef181d6fd0e7a9afba83c3",
    "runs/report016/pool_tda_trak10.npz": "f7ad32146e22b06c07af39d33944c6dc2e15ac3c5fd3754920cf5296943dd49c",
    "runs/report023/qnli/pool.npz": "28af92131ebbbe4f6de719785944b018ef009e56266f849c730cd49e8fb96502",
    "runs/report023/qnli/pool_tda_trak5.npz": "94bd4d098131d29f3fb472bc567bd05de21ab1047cfa0e4c906a879c11cd81dd",
    "runs/report030/qnli/pool_tda_tracin.npz": "adf89927909b119cd92e6ad25eb36ae024a44c0c3b2f99a69415b4a6dd1d3fd3"
}
ATTR = dict(cifar10=["E","P"],qnli=["P","Tn"])

from hashlib import sha256
import numpy as np

B,J,Q=512,64,2000
Ks=(64,128,192,256,384,512,1024,2000)

def plans39(R,M):
    h,z=sha256(),sha256()
    for b in range(B):
        mask=np.random.default_rng([39,R,b,0]).permutation(M)
        a=np.broadcast_to(np.arange(R,dtype=np.int64),(M,R)).copy()
        ix=np.random.default_rng([39,R,b,1]).permuted(a,axis=1)
        p=np.broadcast_to(np.arange(Q,dtype=np.int64),(J,Q)).copy()
        ids=np.random.default_rng([39,R,b,2]).permuted(p,axis=1)
        v=np.concatenate(([b],mask,ix[:,:5].ravel())).astype("<i8")
        h.update(v.tobytes(order="C"))
        z.update(ids.astype("<i4").tobytes(order="C"))
        yield b,mask,ix,ids,h.hexdigest(),z.hexdigest()


def queries(R,b):
    source=np.tile(np.arange(Q,dtype=np.int64),(J,1))
    return np.random.default_rng([39,R,b,2]).permuted(source,axis=1)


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
    check(counts==[64,96,128,192] and not (candidate[0]&~candidate[1]).any(),"budget")
    overlaps = []
    for i,(m,r) in enumerate(CONFIG.values()):
        for j,(p,s) in enumerate(list(CONFIG.values())[:i]):
            size = int((candidate[i]&candidate[j]).sum())
            check(size==min(m,p)*min(r,s),"paired counts")
            overlaps.append(size)
    union = np.logical_or.reduce(candidate)
    check(union.sum()==192 and reserved.sum()==M*5 and not (union & ~reserved).any(),"union")
    return counts+overlaps+[192,int((~reserved).sum()),0]


def get_plan(bank):
    R,M = SIZE[bank]
    data = np.empty((B,1+6*M),dtype="<i8")
    ends = {}
    for b,mask,ix,ids,h,z in plans39(R,M):
        check((np.sort(ids,axis=1)==np.arange(Q)).all() and
              np.array_equal(ids,queries(R,b)),"prefix")
        check((np.sort(ix,axis=1)==np.arange(R)).all(),"permutation")
        structure(mask,ix[:,:5],R)
        data[b] = np.concatenate(([b],mask,ix[:,:5].ravel()))
        if b in (0,B-1):
            ends[b] = (mask.copy(),ix.copy())
    check(z==PREFIX[bank] and sha(data)==h==PIN[bank],"plan")
    data.setflags(write=False)
    return data,ends


def unpack(row,M):
    return row[1:M+1],row[M+1:].reshape(M,5)


def scripts():
    return {p.name:digest(p) for p in (ROOT/"tools").glob("*039.*") if p.suffix in (".py",".cpp")}


def read(name):
    return json.loads((OUT/name).read_bytes())


def frozen(create=False):
    task = ROOT/"reports/039/TASK.md"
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
        paths = dict(zip(["Y",*ATTR[bank]],list(FILES)[3*j:3*j+3],strict=True))
        ok = {}
        for key,path in paths.items():
            check(mod.FILES[path[5:]]==FILES[path],"manifest")
            ok[key] = (ROOT/path).is_file() and digest(ROOT/path)==FILES[path]
        specs[bank] = dict(stamp=stamps[bank],paths=paths,source=src,units=UNITS[bank],
            model=model,methods={k:list(mod.UNITS[k]) for k in ATTR[bank]},plan=PIN[bank],queries=PREFIX[bank],
            dimensions=[*SIZE[bank],Q],available=ok)
    for p,h in VENDOR.items():
        blob=subprocess.check_output(["git","-C",freeze030.SRC,"show",CODE+":"+p.split("/",2)[2]])
        check(sha256(blob).hexdigest()==h and (ROOT/p).read_bytes().replace(b"\r\n",b"\n")==blob,"upstream "+p)
    build=read("build.json")
    check(build["src"]==digest(ROOT/"tools/rank038.cpp") and build["dll"]==digest(OUT/"rank039.dll")
          and tests["build"]==build,"rank kernel")
    lock = dict(files=FILES,vendor=VENDOR,build=build,task=TASK,history=HISTORY,scripts=scripts(),
        tests=seal(tests),code=CODE,data=DATA,environment=env,inputs=specs,appendix=digest(OUT/"history.txt"),
        dependencies={k:digest(ROOT/"tools"/k) for k in ["freeze028.py","freeze030.py","audit036.py","audit037.py","audit038.py","recompute038.py"]},
        budget=dict(B=B,Q=Q,config=CONFIG,reads=[64,96,128,192],chunk=CHUNK,draws=2*4*B,units=UNITS,
                    training=0,attribution=0,downloads=0,paid=0),
        groups=dict(J=J,Ks=list(Ks),full=1),forecast=read("forecast.json"),
        sampling="39,R,b,0/1/2. mask prefix m, physical ix first r sorted, min products union 192. H sorted complement ix[5:]. same j prefix across all, full in original order",
        phases="seal and reread all candidates Orig Ratio Plug P99. H Orig only. reread before pairing",
        definition="appendix C, avg s,p,theta,W in group. cap2, average rank, tau-a, bridge, eps 1e-12. scalar fallback for quadrature",
        rule="Only CIFAR P m64 Orig 3-2 MSE vs matched H. square per j,u then equal mean then b. +/-3 sample MCSE. upper64<0 and lower2000>0 confirm. lower64>0 or upper2000<0 refute. else insufficient. critical failure incomplete",
        diagnostics="Paired delta(k)-delta(Q), D and ordinary rank and slope contrasts MAE7, grid crossings only. omit block and unit. bias squared, between and within. appendix B transfer. Ratio minus each baseline and Ratio3 vs Orig2. strict 3 MCSE, identical unchanged",
        failure="no redraw or substitution. 1e-11 ordinary, 1e-9 integral scores. moments 1e-11+1e-12 max abs. counts exact")
    path = OUT/"lock.json"
    if create:
        confirm(path,lock)
        confirm(OUT/"lock.sha256.json",dict(sha256=seal(lock)))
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
