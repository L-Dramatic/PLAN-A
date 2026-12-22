"""局部编译双倍平均秩与 tau-a 计数。只按查询并行，BLAS 单线程。"""
import ctypes as ct
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import cache
import numpy as np
from freeze042 import OUT,ROOT,check,digest,confirm

WORKERS=6
DLL=OUT/"rank042.dll"
SRC=ROOT/"tools/rank038.cpp"
FLAGS=["-std=c++17","-O3","-shared","-static-libgcc","-static-libstdc++"]
pool=ThreadPoolExecutor(max_workers=WORKERS)


def build():
    OUT.mkdir(exist_ok=True)
    if not DLL.exists():
        subprocess.run(["g++",*FLAGS,SRC,"-o",DLL],check=True)
    confirm(OUT/"build.json",dict(src=digest(SRC),dll=digest(DLL),flags=FLAGS,
            compiler=subprocess.check_output(["g++","-dumpfullversion"]).decode().strip(),threads=WORKERS))


@cache
def kernel():
    lib=ct.CDLL(str(DLL))
    for f,n in [(lib.encode38,4),(lib.corr38,5)]:
        f.argtypes=[ct.c_int]*2+[ct.c_void_p]*n
        f.restype=None
    return lib


def apply(fn,m,q,*arrays):
    check(3<=m<=400 and q>0 and all(a.flags.c_contiguous and len(a)==q for a in arrays),"rank shape")
    step=(q+WORKERS-1)//WORKERS
    jobs=[pool.submit(fn,m,min(step,q-start),*(a.ctypes.data+start*a.strides[0] for a in arrays))
          for start in range(0,q,step)]
    for job in jobs:
        job.result()


def ranks(x):
    check(x.ndim==2 and x.dtype==np.float64 and np.isfinite(x).all(),"rank input")
    m,q=x.shape
    order=np.empty((q,m),np.int32)
    rank=np.empty_like(order)
    ties=np.empty(q,np.int32)
    apply(kernel().encode38,m,q,np.ascontiguousarray(x.T),order,rank,ties)
    check((ties<m*(m-1)//2).all(),"constant")
    return order,rank,ties


def correlate(a,b):
    order,x,_=a
    y=b[1]
    q,m=x.shape
    check(x.shape==y.shape==order.shape and x.dtype==y.dtype==order.dtype==np.int32,"ranks")
    sp=np.empty(q,np.float64)
    num=np.empty(q,np.int32)
    apply(kernel().corr38,m,q,order,x,y,sp,num)
    return sp,num/(m*(m-1)//2)


if __name__=="__main__":
    build()
