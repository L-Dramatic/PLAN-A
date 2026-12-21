"""041 物理行排列、输入、事前锁与分库验收。"""
import json
import os
import platform
import scipy
from freeze030 import ROOT,Q,CODE,DATA,check,digest,confirm,seal,save,sha
import freeze028
import freeze030

import subprocess
B,CHUNK=512,16
OUT = ROOT/"runs/report041"
BANKS = dict(cifar10=freeze028,qnli=freeze030)
SIZE = dict(cifar10=(40,300),qnli=(20,400))
from plan041 import K as Ks, CFG, plan41
CONFIG=dict(zip("OABCF",map(list,CFG)))
UNITS=dict(cifar10=[26,27],qnli=[18,19])
TASK="873ab8b70d830a05067afa7e26e725a36ed2b96e909c71cc07a9892827973c9f"
HISTORY={
    "reports/040/TASK.md": "7ca002fc00322048a3d65bba74eb531349967549e6722b9e3c65a0af5bb80561",
    "reports/040/REPORT.md": "94403ff7517ebdf2d6ecc67b6d452d18a76507b9b8f510d11521f839ef0ef3a0",
    "reports/040/checks.json": "5d5a46dbe98ec63d978a109bd51dce0400a801cad10543cb0a63d21cfd5ad2d2",
    "reports/040/summary.csv": "4ff160621c3f4be78ba9fa145b57385f9d7ee830e574ca373a9e1b5491ae4c38",
    "reports/040/forecast.csv": "d37667b12dcd66ca21dc1d47acc60cf29d4dc5ed57a577adb5bd8cdd47dabdbf",
    "reports/040/mae.csv": "23b179586f4dff217c21d57f48957cf95549a151e7ec0da0d768c44cf13b6d86",
    "reports/040/comparison.csv": "c246770ca7c6716f2754d00e5ba119c4f383f8b839856b1bf8374cf4468aa29e",
    "reports/040/coefficients.csv": "ad55e0d12535b95f09047cfe9befacee5153b0e084a1ef0f53712d5bb68a2c14",
    "reports/040/moment_cifar10_P.csv": "a33724ae1f78711739e99d4679cbdc6f9ed33c7b28827f5e22f5793cfd195a33",
    "reports/039/repeat_cifar10_P.csv": "334fdbc82587b3810d97c223080b6e19ffea7aee9dd36065a6bfb887a684e220",
    "reports/039/forecast.csv": "bb4b37e2e0bb63ef7819c28ec8c54a82d85bc2311559a6b3475088d1fbb18374",
    "tools/source040.py": "77915fe7fda448670bf195327cd78fe23f45269a089788eb3571f8e480fee518",
    "tools/panel040.py": "aea7e07f118f402ebd9720376d9be01f90400240fbcda61e2bf7de8f02314101",
    "tools/metrics040.py": "73289ad54dcf2a0074c3eb0f6fa149f549af683c3bb2b7d60bea9f1ed52fc152",
    "tools/appendix040.py": "6ff4f3d1e2289d9e3049d5329795921ae652ae13bedd624b2bfa7d5e70b888fe",
    "tools/score039.py": "8d2d249d44962bfd3b198fb293918ca7061d611c29b642aa7b6fb0d6157005ba",
    "tools/rank040.py": "f493a7eb6dffcfe1dac487b5a041add77add3215fa9b0050ea5dea1c7eeca3b9",
    "tools/freeze039.py": "1ee86b5e4449ea322cd588837d08d9f9d54ecc29674d538767d3fa686a5b9959",
    "tools/audit039.py": "c0f58d26ef0966c13d091b50b0cd10f79bdd099ac376360e6dfb525ba6be9f53",
    "tools/model037.py": "91a18a8d5dd8663895a884a83522d50b0943e1e066479a5ece69302581e2e3e5",
    "tools/model038.py": "c3124a345f0719515c971cab3b613a7f49fc9f64b1bf5c6a88c3cc8790f58cc0",
    "tools/audit038.py": "bbcfd8ce7505fe244d7fb4dc1885f69bf930e51b91cbd6b1701c380a79b87928",
    "tools/freeze028.py": "d40641690b0477e04f50a3f216119bdb7843782420702acc0429225aa3fdf5b5",
    "tools/freeze030.py": "877005a6f83ae9090677aa0b89c3e3c7e400dd0eb19c569b6c5d17d048a51d7b",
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
PLANS={'cifar10': ['bd5cd3bb54b5b63209c115fb75de087d17e425f6f9e7321c3851f01daac3ad86', 'c618d79f3d68c12492377ef987788b045745851b52b94b82eb050cd45aee6a10', '39f19731995c0fdbbc2066114b6fb14d7227eef2f098f819174f93ac90476e95'], 'qnli': ['be83bc81c9238037c750e619a900aa44f0a3822dd7231b83ecf0a4374d102316', '0d5f4c493a556c5e4c4e7367804ccfba5dfbfb25d9f922ecb2b890dab4de6e71', 'f1e2699f85e1e291b4fe6764f1c3cde5cf1e53cd5271cb7e342420cba318995e']}

def plans41(R,M):
    h,z=sha256(),sha256()
    for b in range(B):
        mask=np.random.default_rng([41,R,b,0]).permutation(M)
        a=np.broadcast_to(np.arange(R,dtype=np.int64),(M,R)).copy()
        ix=np.random.default_rng([41,R,b,1]).permuted(a,axis=1)
        p=np.broadcast_to(np.arange(Q,dtype=np.int64),(J,Q)).copy()
        ids=np.random.default_rng([41,R,b,2]).permuted(p,axis=1)
        v=np.concatenate(([b],mask,ix[:,:5].ravel())).astype("<i8")
        h.update(v.tobytes(order="C"))
        z.update(ids.astype("<i4").tobytes(order="C"))
        yield b,mask,ix,ids,h.hexdigest(),z.hexdigest()


def queries(R,b):
    source=np.tile(np.arange(Q,dtype=np.int64),(J,1))
    return np.random.default_rng([41,R,b,2]).permuted(source,axis=1)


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
    check(counts==[64,96,96,144,192] and not (candidate[0]&~candidate[1]).any(),"budget")
    overlaps = []
    for i,(m,r) in enumerate(CONFIG.values()):
        for j,(p,s) in enumerate(list(CONFIG.values())[:i]):
            size = int((candidate[i]&candidate[j]).sum())
            check(size==min(m,p)*min(r,s),"paired counts")
            overlaps.append(size)
    union = np.logical_or.reduce(candidate)
    check(union.sum()==192 and reserved.sum()==M*5 and not (union & ~reserved).any(),"union")
    o,a,b,c,f=candidate
    check(np.array_equal(o,a&b) and (a|b).sum()==128 and not ((a|b)&~c).any()
          and not (c&~f).any() and not union[mask[64:]].any(),"nested budget")
    return counts+overlaps+[192,(M-64)*(R-5),0]


def get_plan(bank):
    R,M = SIZE[bank]
    data = np.empty((B,1+6*M),dtype="<i8")
    ends = {}
    for b,mask,ix,ids,h,z in plans41(R,M):
        check((np.sort(ids,axis=1)==np.arange(Q)).all() and
              np.array_equal(ids,queries(R,b)),"prefix")
        check((np.sort(ix,axis=1)==np.arange(R)).all(),"permutation")
        structure(mask,ix[:,:5],R)
        data[b] = np.concatenate(([b],mask,ix[:,:5].ravel()))
        if b in (0,B-1):
            ends[b] = (mask.copy(),ix.copy())
    check([h,z]==PLANS[bank][:2] and sha(data)==h,"plan")
    data.setflags(write=False)
    return data,ends


def unpack(row,M):
    return row[1:M+1],row[M+1:].reshape(M,5)


def scripts():
    return {p.name:digest(p) for p in (ROOT/"tools").glob("*041.*") if p.suffix in (".py",".cpp")}


def read(name):
    return json.loads((OUT/name).read_bytes())


def frozen(create=False):
    task = ROOT/"reports/041/TASK.md"
    check(digest(task if task.exists() else ROOT/"CODEX_NEXT.md")==TASK,"task")
    for p,h in HISTORY.items():
        if p=="reports/040/REPORT.md":
            check(sha256((ROOT/p).read_bytes().replace(b"](TASK.md)",b"](../../CODEX_NEXT.md)")).hexdigest()==h,p)
        else:
            check(digest(ROOT/p)==h,p)
    check(digest(ROOT/"runs/report040/lock.json")=="7974d614c2d12db361e211d758425fc7e2c94f3bdd371aba87913b87108c34ef","prior")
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
            check(plan41(*SIZE[bank])==PLANS[bank],"appendix B")
        paths = dict(zip(["Y",*ATTR[bank]],list(FILES)[3*j:3*j+3],strict=True))
        ok = {}
        for key,path in paths.items():
            check(mod.FILES[path[5:]]==FILES[path],"manifest")
            ok[key] = (ROOT/path).is_file() and digest(ROOT/path)==FILES[path]
        specs[bank] = dict(stamp=stamps[bank],paths=paths,source=src,units=UNITS[bank],
            model=model,methods={k:list(mod.UNITS[k]) for k in ATTR[bank]},hashes=PLANS[bank],
            dimensions=[*SIZE[bank],Q],available=ok)
    for p,h in VENDOR.items():
        blob=subprocess.check_output(["git","-C",freeze030.SRC,"show",CODE+":"+p.split("/",2)[2]])
        check(sha256(blob).hexdigest()==h and (ROOT/p).read_bytes().replace(b"\r\n",b"\n")==blob,"upstream "+p)
    build=read("build.json")
    check(build["src"]==digest(ROOT/"tools/rank038.cpp") and build["dll"]==digest(OUT/"rank041.dll")
          and tests["build"]==build,"rank kernel")
    lock = dict(files=FILES,vendor=VENDOR,build=build,task=TASK,history=HISTORY,scripts=scripts(),
        tests=seal(tests),code=CODE,data=DATA,environment=env,inputs=specs,appendix=digest(OUT/"history.txt"),
        dependencies={k:digest(ROOT/"tools"/k) for k in ["freeze028.py","freeze030.py","audit036.py","audit037.py","audit038.py","recompute038.py"]},
        budget=dict(B=B,Q=Q,config=CONFIG,reads=[64,96,96,144,192],chunk=CHUNK,draws=2*5*B,units=UNITS,
                    training=0,attribution=0,downloads=0,paid=0),
        groups=dict(J=J,Ks=list(Ks),full=1),forecast=read("forecast.json"),
        sampling="41,R,b,0/1/2. mask prefix m, physical ix first r sorted, min products union 192. H sorted mask[64:] complement ix[5:]. same j prefix across all, full in original order",
        phases="seal and reread all candidates Orig Ratio Plug P99 Half=(Ratio+Plug)/2. H Orig only. reread before pairing",
        definition="section 4.1, avg s,p,theta,W in group. cap2, average rank, tau-a, bridge, eps 1e-12. fallback Orig on small denominator / invalid noise",
        rule="CIFAR P Orig B-A MSE vs matched Hout. square per j,u then equal mean then b. +/-3 sample MCSE. both lower>0 confirm, either upper<0 refute at 64,2000; else insufficient; critical failure incomplete",
        diagnostics="Sections 5-6 task pinned. AO BO BA CA, sign pairs, delete block and unit. Vq+C. 7 within and 2 crossed, F original 8 balanced. CA confirm upper64<0 and lower2000>0. New 160/224 and old, nine small, full. Appendix C frozen.",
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
    check(digest(OUT/"lock.json")==seal(lock),"lock before arrays")
    import time
    guard=OUT/(bank+"_access.json")
    if not guard.exists():
        confirm(guard,dict(lock=seal(lock),lock_ns=(OUT/"lock.sha256.json").stat().st_mtime_ns,
                           first_read_gate_ns=time.time_ns()))
    gate=read(guard.name)
    check(gate["lock"]==seal(lock) and gate["first_read_gate_ns"]>=gate["lock_ns"],"time order")
    pool = load_pool(verified("Y"))
    a=pool.subsets
    check(a.shape[0]==SIZE[bank][1] and ((a==0)|(a==1)).all(),"membership")
    keys=[v.tobytes() for v in np.packbits(a,axis=1)]
    duplicates=sum(x==w for j,x in enumerate(keys) for w in keys[:j])
    collisions=[0]*3
    for b in range(B):
        mask=np.random.default_rng([41,SIZE[bank][0],b,0]).permutation(len(keys))
        ref={keys[p] for p in mask[64:]}
        for i,m in enumerate((32,48,64)):
            collisions[i]+=len({keys[p] for p in mask[:m]}&ref)
    check(not any(collisions),"membership overlap")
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
    receipt = dict(lock=seal(lock),gate=gate,units=UNITS[bank],attrs=list(selected),failed=failed,nested=True,
                   matched=True,duplicates=duplicates,collisions=collisions,train=sha(pool.train_idx),query=sha(pool.query_idx),finite=True,dtype="float64",subset_sha16=sub,bank=bank)
    confirm(OUT/(bank+".json"),receipt)
    check(selected,"no available methods")
    xs = np.stack([x for group in selected.values() for x in group])
    xs.setflags(write=False)
    return xs,y,receipt


if __name__=="__main__":
    print(seal(frozen(True)),PLANS)
