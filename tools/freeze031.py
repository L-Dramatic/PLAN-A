"""031 只读双库、冻结计划及校验。"""
import json
import os
import platform
import scipy
import freeze028
import freeze030
from freeze030 import ROOT,CONFIG,B,CHUNK,Q,CODE,DATA,check,digest,confirm,seal,save,sha

OUT = ROOT/"runs/report031"
BANKS = dict(cifar10=freeze028,qnli=freeze030)
SIZE = dict(cifar10=(40,300),qnli=(20,400))
PIN = dict(cifar10="ea3492d3cea7a31e870bae5086655ee5a86769b0fc7ea397cc40687db370229f",
           qnli="8cd1a7da258e64fb844f456f1c9288b0b79b5f77864fee85d9c00b9ef373fad0")
TASK = "789239235006985bf8a87fe50f9f02237460f44b9a1667cc249587cba97ca228"
HISTORY = {
    "reports/030/TASK.md": "9ff47f4f640f7f18666b47519c823551a320e284b8adf92a462a5a1ec739b402",
    "reports/030/checks.json": "8e5071d4a41cc37ee08783dbff5cf4380ae48d873a1f2b2b0a6fa60b2103d952",
    "reports/030/forecast.json": "c2bbddc0d02908b4b2827a82f1ce3aee641f5c1bf7144566161e74afbb6ef424",
    "reports/030/repeat.csv": "21688de28a4522a1f59e90df72a79ce95001a7123d4ea81a77f3d7bc01e6ddd5",
    "reports/029/repeat.csv": "7e0f33f30d6d032a6591708f3bd515b8d61849a25b38d96e5f8c1d6d90e6fd5a",
    "reports/028/repeat.csv": "0c3d5987b151d63090ba120afed8cc7a68df001c7f020a205cdfef4a7c4993a4",
    "reports/028/forecast.json": "24d9d72ed48dc24315171dbfbb3eabd90f13e1acf92101523097a4150c84f5a9",
    "tools/freeze028.py": "d40641690b0477e04f50a3f216119bdb7843782420702acc0429225aa3fdf5b5",
    "tools/freeze030.py": "877005a6f83ae9090677aa0b89c3e3c7e400dd0eb19c569b6c5d17d048a51d7b",
    "tools/forecast030.py": "62775ed0d85bf224fae884b1decc0cebc14a1fc484654bda938d754beef7b2a8",
    "tools/predict030.py": "a387acf9bfa78e2ed506426220396d97ab8e11d8b51ab03d594c0f1918042975"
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
        def rng(j): return np.random.default_rng([31,R,b,j])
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


def scripts():
    return {p.name:digest(p) for p in (ROOT/"tools").glob("*031.py") if p.name!="summarize031.py"}


def read(name):
    return json.loads((OUT/name).read_bytes())


def frozen(create=False):
    task = ROOT/"reports/031/TASK.md"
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
    for bank,mod in BANKS.items():
        stamps,src = mod.upstream()
        check(mod.CODE==CODE and mod.DATA==DATA,"version")
        if create:
            get_plan(bank)
        inputs[bank] = dict(stamp=stamps[bank],files=mod.FILES,source=src,unit=0,
                            methods=list(mod.ATTR),plan=PIN[bank],dimensions=[*SIZE[bank],Q])
    lock = dict(task=TASK,history=HISTORY,scripts=scripts(),tests=seal(tests),code=CODE,data=DATA,
        dependencies={"freeze029.py":digest(ROOT/"tools/freeze029.py")},environment=env,inputs=inputs,
        budget=dict(B=B,Q=Q,config=CONFIG,reads=500,chunk=CHUNK,draws=2*2*3*B,
                    training=0,attribution=0,downloads=0,paid=0),
        sampling="task section 3. W independent, L balanced, N distinct per position, N0 same N statistics. shared indices and methods; c=1/r except N subtract 1/R",
        forecast="section 4. full bank Pearson, W to L variance via beta squared times Var(D) change vs zero. no N/N0 forecast",
        rule="CIFAR P k2000. variance A-B W lower>0 and L upper<0 retain; W upper<0 or L lower>0 stop; else insufficient. missing incomplete. +/-3 synchronized jackknife SE, 64 omissions",
        secondary="J and forecast vs zero, slope, MSE and variance contrasts, P/G k100, QNLI. No rescue",
        failure="missing or invalid affected data incomplete. no deletion, redraw or substitution",
        prior="028-030 results and retrospective regressions known. 031 plan hashes known. no new scores seen")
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
    mod = BANKS[bank]
    spec = lock["inputs"][bank]
    def path(p):
        f = ROOT/"runs"/p
        check(digest(f)==mod.FILES[p],"input "+f.name)
        return f
    yp,*files = mod.FILES
    if bank=="qnli":
        files = [files[1],files[2],files[0]]
    pool = load_pool(path(yp))
    y = pool.margins
    sub = subsets_digest(pool.subsets)
    check(pool.dataset==bank and pool.seed_mode=="nested" and bank_stamp(pool)==spec["stamp"]
          and list(y.shape)==spec["dimensions"] and y.dtype==np.float64 and np.isfinite(y).all(),"bank")
    y.setflags(write=False)
    xs,units = {},{}
    for i,p in zip(mod.ATTR,files,strict=True):
        tda = load_pool_tda(path(p))
        x = predictions_tda(pool,tda,[0])
        unit = (tda.method,tda.inner,tda.e_features,tda.R_tda)
        check(unit==mod.UNITS[i] and tda.dataset==bank and sub==tda.subsets_sha16
              and np.array_equal(pool.train_idx,tda.train_idx) and np.array_equal(pool.query_idx,tda.query_idx)
              and np.array_equal(x,tda.g[0]) and x.dtype==tda.g.dtype==np.float64 and np.isfinite(x).all()
              and x.shape==(tda.M,tda.Q)==y.shape[1:],"pairing "+i)
        xs[i] = x.copy()
        xs[i].setflags(write=False)
        units[i] = list(unit)
        del tda,x
    receipt = dict(lock=seal(lock),units=units,nested=True,matched=True,finite=True,dtype="float64",
                   subset_sha16=sub,bank=bank)
    confirm(OUT/(bank+".json"),receipt)
    return xs,y,receipt


if __name__=="__main__":
    print(seal(frozen(True)),PIN)
