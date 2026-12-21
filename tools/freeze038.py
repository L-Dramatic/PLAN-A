"""038 物理行排列、输入、事前锁与分库验收。"""
import json
import os
import platform
import scipy
from freeze030 import ROOT,Q,CODE,DATA,check,digest,confirm,seal,save,sha
import freeze028
import freeze030

import subprocess
B,CHUNK=512,16
OUT = ROOT/"runs/report038"
BANKS = dict(cifar10=freeze028,qnli=freeze030)
SIZE = dict(cifar10=(40,300),qnli=(20,400))
CONFIG = {f"{m}x{r}":[m,r] for m in (32,64) for r in (2,3)}
UNITS = dict(cifar10=[22,23],qnli=[18,19])
PIN = dict(cifar10="6eb8b9cfb0de308599d45d144c670fce9435b3fe463876614c81753d7c46a69d",
           qnli="39f68c8fb6da61e3ab478733cdc68391ec403ea8cee240fc41f9c1c6fb5a22ae")
TASK = "2dcc9ceea13396555a91883b85bb3a1a4157c03a96ab0442fc027321d1b38b29"
HISTORY = {
    "reports/037/TASK.md": "c708b3e3440f97633376d3548c9a0c21fd166187e6c5eb6a7f1e03732d6ade42",
    "reports/037/checks.json": "3935e86b428a11686c381766b254e3409f65600a821e3e4fa823ec928f3a7114",
    "reports/037/summary.csv": "8984f6f1f999326f85b0991b561c999553d2b9d9f672b657ae72e295c8fb8da1",
    "reports/037/gains.csv": "4f16884e0e8223cd90082c4a953cfae8eeb73b5739c5f41b4b6569b30110736e",
    "reports/037/replica.csv": "880556c500a63c474b3276f64c35e8354ff4a31118befb7c411b01707fbab776",
    "reports/037/comparison.csv": "d047668f93f1439473608b57995fbb0aebbd34741acb5647a146bfc72c41aa1a",
    "reports/019/repeat.csv": "2244b2fa86fba80d7a2cd227abf351c4016255d4bd1f3fc69761161960956bfe",
    "reports/020/repeat.csv": "06b54c96e77ee4d20a617ab49e34bf8118aba77f5d66881438a48545ef1c8146",
    "tools/freeze037.py": "4e97edc9eeb6fa5ccce89ca7b3ce5dae20740e3830c74c94745f3fcebcbfb875",
    "tools/model037.py": "91a18a8d5dd8663895a884a83522d50b0943e1e066479a5ece69302581e2e3e5",
    "tools/score037.py": "5c5697be214bbcaa91828012cab229e7b6819360eb02123c1631a3127d0f2e2e",
    "tools/reference037.py": "6fc90505662ce052401ff6f44a723ca9afedaf7513b43a6d7ea8728a5b4cb9e5",
    "tools/metrics037.py": "04ab74c973a8d0898e8e3d91277f9368a811969659f0a21b896930fce011b0f6",
    "tools/components019.py": "6ae18372ebdb754300780d8f17fda4b80fa3c813f0a09e40b07d0940a3595dbf",
    "tools/components020.py": "1ed9c10657386f15cd2f3e03dcd2903516c9a08a81740ef48fc25a44f0883e0b",
    "reports/037/repeat_cifar10_128x2.csv": "0c089dbbc9df35211f3c257a370c6a3d1a81eaee2979416dd11bb1c4ce114305",
    "reports/037/repeat_cifar10_128x3.csv": "0efa4459d8723306e77d1317223ab3bec704adb5ec309a8e248d2139ef6c8e86",
    "reports/037/repeat_cifar10_32x2.csv": "7a61a67582f8cc7b0631035bdb87122cb595cc5953acc8364a7dce5b13328a97",
    "reports/037/repeat_cifar10_32x3.csv": "694043a7ac31953c7830bb1cac73dd756558fb319f02d2cff5e33a36fa688e45",
    "reports/037/repeat_cifar10_64x2.csv": "3bc0e84595fad3f7936fa3f9d6afea1666720aec13a9a45d9fed8ff5c2da98e0",
    "reports/037/repeat_cifar10_64x3.csv": "8f804037f8aaec17327e6ab779258d8d0c6f7e44ed9c84657c06008f8a75efa3",
    "reports/037/repeat_qnli_128x2.csv": "5133e72c1cd048f4be046e58305a8321c4bf08a82883ae9066a1791206775ebb",
    "reports/037/repeat_qnli_128x3.csv": "d76caa36994ca6f6badd5d7527bc8ff1447eb3de5f8c8398c43d032154037680",
    "reports/037/repeat_qnli_32x2.csv": "2d6929d83b402c68c93af9581d177f9142397e26fee253a49084adde94d8e70e",
    "reports/037/repeat_qnli_32x3.csv": "b5b7cdb9a7707c379222cae54e69846616845e50c1fc729add1dceac3b718131",
    "reports/037/repeat_qnli_64x2.csv": "d2c511c550cb3bf76267796ce2fe30cd8bde2b319f12e4b23a1d65020b607a1a",
    "reports/037/repeat_qnli_64x3.csv": "13b6c928cca2bb54a7e403c80e56c5947a22b30582bff27c0185c82654b8e776",
    "reports/036/summary.csv": "7ddfc78a18954c5d38ec7cbb8a31411271592827a56a50a4d32fbb281e340415"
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

def plans38(R,M):
    h=sha256()
    for b in range(512):
        mask=np.random.default_rng([38,R,b,0]).permutation(M)
        ids=np.broadcast_to(np.arange(R,dtype=np.int64),(M,R)).copy()
        ix=np.random.default_rng([38,R,b,1]).permuted(ids,axis=1)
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
    for b,mask,ix,h in plans38(R,M):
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
    return {p.name:digest(p) for p in (ROOT/"tools").glob("*038.*") if p.suffix in (".py",".cpp")}


def read(name):
    return json.loads((OUT/name).read_bytes())


def frozen(create=False):
    task = ROOT/"reports/038/TASK.md"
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
            model=model,methods={k:list(mod.UNITS[k]) for k in ATTR[bank]},plan=PIN[bank],
            dimensions=[*SIZE[bank],Q],available=ok)
    for p,h in VENDOR.items():
        blob=subprocess.check_output(["git","-C",freeze030.SRC,"show",CODE+":"+p.split("/",2)[2]])
        check(sha256(blob).hexdigest()==h and (ROOT/p).read_bytes().replace(b"\r\n",b"\n")==blob,"upstream "+p)
    build=read("build.json")
    check(build["src"]==digest(ROOT/"tools/rank038.cpp") and build["dll"]==digest(OUT/"rank038.dll")
          and tests["build"]==build,"rank kernel")
    lock = dict(files=FILES,vendor=VENDOR,build=build,task=TASK,history=HISTORY,scripts=scripts(),
        tests=seal(tests),code=CODE,data=DATA,environment=env,inputs=specs,appendix=digest(OUT/"history.txt"),
        dependencies={k:digest(ROOT/"tools"/k) for k in ["freeze028.py","freeze030.py","audit036.py","audit037.py"]},
        budget=dict(B=B,Q=Q,config=CONFIG,reads=[64,96,128,192],chunk=CHUNK,draws=2*4*B,units=UNITS,
                    training=0,attribution=0,downloads=0,paid=0),
        sampling="38,R,b,0/1. mask prefix m, physical ix first r then sorted, min products union 192. H all rows sorted ix[5:]",
        phases="seal then reread all candidates Orig Ratio Num Beta Med Plug P99 Skip Ratio3. H Orig only. reread then pair",
        definition="fixed _estimate corrected, cap2, average rank, tau-a, U statistic, bridge, epsilon 1e-12. appendix A",
        rule="Only CIFAR P 64x3 Ratio minus Orig loss vs H, predict negative. square per unit, equal mean then across b. +/-3 sample MCSE. upper<0 confirm, lower>0 refute, else insufficient, identical unchanged, critical failures incomplete",
        diagnostics="CIFAR P 64x2 Ratio better than Beta, QNLI P 32x2 better than Num. Compare Ratio vs each and all vs Orig. theta Orig Ratio 3-2 losses; primary point Ratio3reads vs Orig2reads and paired difference in differences. leave one block or unit, bias2 and variance, H shift. equal four configs RMSE with posthoc linear k overall/by r/by config, unclipped",
        failure="no redraw, no substitution. missing incomplete. 1e-11 scores, 1e-9 integration, raw moments 1e-11+1e-12 max abs, exact ties counts and thresholds")
    lock["initial_lock"]="c755607d9e01016e135196bb5fc3bf12eb36c4632ad4653a6de99a24a73e5de5"
    lock["first_candidate"]="ae9f9fbcdf63960bfed1c5f83a383f3fb117ed999cba32a019e9a56e8e50be5e"
    lock["repair"]="CIFAR b=0 32x2 covariance audit, one column outside original bound. Use independent row loop in physical order. Preserve original QNLI values, re-audit endpoints. No scoring, tolerance, plan or decision changes."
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
