"""032 新流、固定查询组、输入和事前锁。"""
import json
import os
import platform
import scipy
from freeze030 import ROOT,CONFIG,B,CHUNK,Q,CODE,DATA,check,digest,confirm,seal,save,sha
import freeze028
import freeze030

OUT = ROOT/"runs/report032"
BANKS = dict(cifar10=freeze028,qnli=freeze030)
SIZE = dict(cifar10=(40,300),qnli=(20,400))
UNITS = [2,3,4,5]
KS = (100,500,2000)
PIN = dict(cifar10="a9e2f7c17a1abcfb08230f5244bf9c08c7953e471607d2c70253bf71373d783a",
           qnli="bb007b3e788ddfc797c6d6f4442177bfeaf0b0cb375bc9b64331f14689afcaea")
GROUP = dict(cifar10="17832a2c6e718d93fa8f3e21975a587b0b6dbced78523868daa338a9c6edc046",
             qnli="b0c3d5c6ceb7b0c60d5508a4d75f6908c90202d85410b4bb7619fbc85ec6cf8b")
TASK = "6ee67a0b551ebd49177a347614a17e4dca248030e07d4dfc92fd772286461f4c"
HISTORY = {
    "reports/031/TASK.md": "789239235006985bf8a87fe50f9f02237460f44b9a1667cc249587cba97ca228",
    "reports/031/checks.json": "0024f547460810794e9b7a4c004eaf2cf2bd2fdfea5de6f77a5fcd39ec58efcc",
    "reports/031/forecast.json": "b22acab4fd2ad58bcebecd4ddd912a46c691c6f10d1544fdd627c5011fefd382",
    "reports/031/repeat.csv": "1b04b46c88acc92661ad95bb319194a2f68a272e8e3621f6478a22cc0ccf23ea",
    "reports/031/summary.csv": "f399118fdf2c0ce3d50f53750c8b5be31c115a61243e928b19bb8e5cf604b209",
    "tools/freeze031.py": "5dee67c67cb97fd8e8c7291093d6e5d334fbbcc9dc7f70af1b6dbfc5712754fe",
    "tools/predict031.py": "fa832bab70a760f8fd26c6df1b310674ecbc81cfa44dd1a85f966a70226e3f3e",
    "tools/forecast031.py": "2726f16f05643d4d203240d38b9e7e060f932cbdcb341cd5b3eee4d46e1dbc55"
}
FILES = {
    "runs/report015/cifar10/pool.npz": "28f4eabb9fca617ec9d45bd32fd3e95d8217acb66ec1df2ee555096fb1b620b1",
    "runs/report016/pool_tda_trak10.npz": "f7ad32146e22b06c07af39d33944c6dc2e15ac3c5fd3754920cf5296943dd49c",
    "runs/report023/qnli/pool.npz": "28af92131ebbbe4f6de719785944b018ef009e56266f849c730cd49e8fb96502",
    "runs/report023/qnli/pool_tda_trak5.npz": "94bd4d098131d29f3fb472bc567bd05de21ab1047cfa0e4c906a879c11cd81dd"
}

import itertools, math, hashlib
import numpy as np

def table(R,r):
    items=[]
    for t in itertools.product(range(r),repeat=r):
        if t[0] or any(t[j]>max(t[:j])+1 for j in range(1,r)):
            continue
        d=sum(t[i]==t[j] for i in range(r) for j in range(i))
        items.append((d,t,math.perm(R,max(t)+1)))
    d,p,w=zip(*sorted(items))
    K=R**5
    edges=np.cumsum(np.array(w,dtype=np.int64)*(K//R**r))
    assert edges[-1]==K
    return np.array(d),np.array(p),edges

def plans(R,M):
    tables=[table(R,r) for r in (2,5)]
    K=R**5
    digest=hashlib.sha256()
    for b in range(2048):
        def rng(j): return np.random.default_rng([32,R,b,j])
        a=rng(0).integers(M,size=250,dtype=np.int64)
        labels=rng(1).permuted(np.tile(np.arange(R,dtype=np.int64),(250,1)),axis=1)[:,:5]
        u=rng(2).integers(K,size=250,dtype=np.int64)
        tie=rng(3).permutation(250)
        shift=rng(4).integers(K,size=2,dtype=np.int64)
        row=[np.array([b]),a]
        block=[]
        for c,(m,r) in enumerate([(250,2),(100,5)]):
            d,p,edges=tables[c]
            v=balance(u[:m],tie[:m],K,shift[c])
            L=labels[:m,:r]
            def indices(z):
                pattern=p[np.searchsorted(edges,z,side='right')]
                return np.take_along_axis(L,pattern,axis=1)
            arms=(indices(u[:m]),indices(v),L)
            row.extend(t.ravel(order='C') for t in arms)
            block.append(arms)
        record=np.concatenate(row).astype('<i8')
        assert record.size==3251
        digest.update(record.tobytes())
        yield a,block,digest.hexdigest()


def balance(u,tie,K,shift):
    m=len(u)
    ix=np.lexsort((tie,u))
    v=np.empty(m,dtype=np.int64)
    v[ix]=(np.arange(m,dtype=np.int64)*K+shift)//m
    return v


def moments(R,m,r):
    d,_,edges = table(R,r)
    K = R**5
    breaks = sorted({0,K,*[int(m*e%K) for e in edges]})
    first = second = 0
    for lo,hi in zip(breaks,breaks[1:]):
        grid = (np.arange(m,dtype=np.int64)*K+lo)//m
        total = int(d[np.searchsorted(edges,grid,side="right")].sum())
        first += total*(hi-lo)
        second += total**2*(hi-lo)
    mean = m*r*(r-1)/(2*R)
    check(first/K==mean,"D mean")
    return dict(mean=mean,W=mean*(1-1/R),L=(second*K-first**2)/K**2)


def get_plan(bank):
    rows = []
    for b,(a,block,h) in enumerate(plans(*SIZE[bank])):
        rows.append(np.concatenate([[b],a]+[u.ravel() for group in block for u in group]))
    data = np.asarray(rows,dtype="<i8")
    check(data.shape==(B,3251) and h==sha(data)==PIN[bank],"plan")
    data.setflags(write=False)
    return data



from hashlib import sha256
def panels(R):
    p=np.asarray([np.random.default_rng([32,R,9000,h]).permutation(2000)[:500]
                  for h in range(128)],dtype='<i8')
    assert p.shape==(128,500) and all(len(set(v))==500 for v in p)
    return p,sha256(p.tobytes(order="C")).hexdigest()


def groups(bank):
    p,h = panels(SIZE[bank][0])
    check(h==GROUP[bank] and sha(p)==h,"panel hash")
    return p


def scripts():
    return {p.name:digest(p) for p in (ROOT/"tools").glob("*032.py") if p.name!="summarize032.py"}


def read(name):
    return json.loads((OUT/name).read_bytes())


def frozen(create=False):
    task = ROOT/"reports/032/TASK.md"
    check(digest(task if task.exists() else ROOT/"CODEX_NEXT.md")==TASK,"task")
    for p,h in HISTORY.items():
        check(digest(ROOT/p)==h,p)
    tests = read("tests.json")
    check(tests["scripts"]==scripts() and tests["passed"],"tests")
    env = dict(system=platform.system(),python=platform.python_version(),numpy=np.__version__,
               scipy=scipy.__version__,device="CPU",threads=[os.getenv(k) for k in
               ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")])
    check(env["numpy"]=="2.3.5" and env["threads"]==["1"]*3,"environment")

    inputs = {}
    for j,(bank,mod) in enumerate(BANKS.items()):
        stamps,src = mod.upstream()
        check(mod.CODE==CODE and mod.DATA==DATA,"version")
        if create:
            get_plan(bank)
            groups(bank)
        files = dict(list(FILES.items())[2*j:2*j+2])
        for path,h in files.items():
            check(mod.FILES[path[5:]]==h and digest(ROOT/path)==h,"input "+path)
        inputs[bank] = dict(stamp=stamps[bank],files=files,source=src,units=UNITS,
            method=list(mod.UNITS["P"]),plan=PIN[bank],panels=GROUP[bank],dimensions=[*SIZE[bank],Q])
    lock = dict(task=TASK,history=HISTORY,scripts=scripts(),tests=seal(tests),code=CODE,data=DATA,
        dependencies={k:digest(ROOT/"tools"/k) for k in ["freeze028.py","freeze030.py","test_shared031.py","metrics031.py"]},
        environment=env,inputs=inputs,
        budget=dict(B=B,Q=Q,config=CONFIG,reads=500,chunk=CHUNK,draws=2*2*3*B,panels=128,
                    units=UNITS,ks=list(KS),training=0,attribution=0,downloads=0,paid=0),
        sampling="031 generator prefix 32. shared W, L, N. c=1/r except N subtract 1/R. no N0",
        forecast="U=E(mean g)^2, g=tau*lambda. F=U*[R/((R-1)mr(r-1))]^2*(varW-varL). Jhat=mean_unit(FA-FB). k100,500,2000",
        rule="CIFAR k500. mean of four unit risks, paired b only. W lower>0 and L upper<0 retain; W upper<0 or L lower>0 stop; else insufficient. missing incomplete. +/-3 sample SE; 64 omissions",
        secondary="J, paired prediction loss vs zero and Jhat2000; same b. section 5 all unit and pooled contrasts, six absolute comparisons, omit units, s/k and off products, bias and covariance, 128 fixed panels, roots and full variance. no rescue",
        failure="incomplete on missing, nonfinite, zero variance or drift. no refill or redraw",
        prior="031 post hoc k500 known; fixed now, not blind. same files loaded before. repository prior TRAK unit scoring 0 and CIFAR 1; no individual 2-5 results found. plan and panel hashes known. no new scores seen")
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
    yp,pp = spec["files"]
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
    return xs,y,receipt


if __name__=="__main__":
    print(seal(frozen(True)),PIN,GROUP)
