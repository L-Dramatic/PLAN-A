"""分块操作与候选入口。输入验证在读取正式数组之前完成。"""
import json
import time
import numpy as np
from freeze041 import (OUT,B,CHUNK,Q,SIZE,BANKS,CONFIG,check,frozen,inputs,read,
                       confirm,seal,digest,sha,get_plan,unpack,structure,queries,J,Ks)
from score041 import score,fields


def select(x,y,mask,first,m,r):
    j=mask[:m]
    chosen=np.sort(first[j,:r],axis=1)
    return x[:,j],np.ascontiguousarray(y[chosen.T,j])


def candidate(x,y,row,end):
    R,M,q=y.shape
    mask,first=unpack(row,M)
    counts=structure(mask,first,R)
    ids=queries(R,int(row[0]))
    out={}
    for cfg,(m,r) in CONFIG.items():
        xx,ma=select(x,y,mask,first,m,r)
        if end is not None:
            order,ix=end
            raw=np.stack([y[sorted(ix[p,:r]),p] for p in order[:m]],axis=1)
            check(np.array_equal(ma,raw) and np.array_equal(xx,x[:,order[:m]]),"selection")
        vals,audits=score(xx,ma,ids,endpoint=end is not None)
        out[cfg]=dict(vals=vals,audits=audits)
    return dict(b=int(row[0]),counts=counts,out=out)


def binding(bank,lock,prior=None):
    receipt=read(bank+".json")
    check(receipt["lock"]==seal(lock),"bank receipt")
    return dict(bank=bank,attrs=receipt["attrs"],units=receipt["units"],lock=seal(lock),
                scripts=seal(lock["scripts"]),inputs=seal(receipt),files=seal(lock["inputs"][bank]),
                dimensions=lock["inputs"][bank]["dimensions"],config=CONFIG,prior=prior)


def checkpoint(folder,stage,bind,rows,worker=None):
    bank=bind["bank"]
    cfg=CONFIG if stage=="candidate" else {"H":(SIZE[bank][1]-64,SIZE[bank][0]-5)}
    n=len(bind["attrs"])*len(bind["units"])
    name=f"{stage}_{bank}_{rows[0,0]:04d}"
    path=folder/(name+".json")
    ref=stage=="reference"
    shape=[len(rows),len(cfg),n,J*(len(Ks)-1)+1,len(fields(ref))]
    key=dict(bind=bind,stage=stage,shape=shape,plan=sha(rows),columns=list(fields(ref)),
             prefix=seal([sha(queries(SIZE[bank][0],int(row[0]))) for row in rows]))
    binary=path.with_suffix(".npy")
    if not path.exists():
        check(worker is not None,"missing "+name)
        items=[worker(row) for row in rows]
        arr=np.array([[item["out"][k].pop("vals") for k in cfg] for item in items])
        check(arr.shape==tuple(shape) and np.isfinite(arr).all(),"block")
        tmp=path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.save(f,arr,allow_pickle=False)
        tmp.replace(binary)
        data=dict(key=key,items=items,values=digest(binary))
        confirm(path,dict(data=data,sha256=seal(data)))
    doc=json.loads(path.read_bytes())
    data=doc["data"]
    check(key==data["key"] and seal(data)==doc["sha256"] and digest(binary)==data["values"],"block drift")
    array=np.load(binary,allow_pickle=False)
    check(list(array.shape)==shape and array.dtype==np.float64 and np.isfinite(array).all(),"values")
    items=data["items"]
    check([i["b"] for i in items]==rows[:,0].tolist(),"block coverage")
    for item,mat in zip(items,array):
        check(set(item["out"])==set(cfg),"config")
        for k,z in zip(cfg,mat):
            check(len(item["out"][k]["audits"])==(n if item["b"] in (0,B-1) else 0),"audit shape")
            item["out"][k]["vals"]=z
    return items,doc["sha256"]


def chunks(stage,bind,plan,worker=None):
    check(len(plan)==B and np.array_equal(plan[:,0],np.arange(B)),"plan")
    for i in range(0,B,CHUNK):
        yield checkpoint(OUT,stage,bind,plan[i:i+CHUNK],worker)
        if worker and (i+CHUNK)%128==0:
            print(stage,bind["bank"],i+CHUNK,flush=True)


def sealed(stage,bind,plan,worker=None):
    blocks=[h for _,h in chunks(stage,bind,plan,worker)]
    check(len(blocks)==B//CHUNK==len(list(OUT.glob(stage+"_"+bind["bank"]+"_[0-9]*.json"))),"blocks")
    return dict(binding=bind,blocks=blocks)


def receipt(stage,lock):
    doc=read(stage+".json")
    check(doc["lock"]==seal(lock) and seal(doc)==digest(OUT/(stage+".json"))==
          read(stage+".sha256.json")["sha256"],"phase receipt")
    return doc


def phase(stage,fn,prior=None):
    lock=frozen()
    previous=receipt(prior,lock) if prior else None
    done,failed={},{}
    for bank in BANKS:
        timer=OUT/f"{stage}_{bank}_time.json"
        start,cpu=time.perf_counter(),time.process_time()
        try:
            plan,ends=get_plan(bank)
            if prior:
                check(previous["done"][bank]==sealed(prior,binding(bank,lock),plan),"prior")
            done[bank]=fn(bank,lock,plan,ends,previous)
            check(done[bank]==sealed(stage,done[bank]["binding"],plan),"reread")
        except (OSError,ValueError,ArithmeticError,AssertionError,KeyError,IndexError) as exc:
            import traceback
            done.pop(bank,None)
            traceback.print_exc()
            failed[bank]=type(exc).__name__
            confirm(OUT/f"failure_{stage}_{bank}_{time.time_ns()}.json",dict(error=type(exc).__name__))
        if not timer.exists() and bank in done:
            confirm(timer,dict(seconds=time.perf_counter()-start,cpu=time.process_time()-cpu))
    doc=dict(lock=seal(lock),done=done,failed=failed)
    check(done,"phase failed")
    confirm(OUT/(stage+".json"),doc)
    confirm(OUT/(stage+".sha256.json"),dict(sha256=seal(doc)))
    check(receipt(stage,lock)==doc,"phase")
    print(stage,seal(doc),list(done),failed)


def run(bank,lock,plan,ends,previous):
    x,y,_=inputs(bank,lock)
    return sealed("candidate",binding(bank,lock),plan,lambda row:candidate(x,y,row,ends.get(int(row[0]))))


if __name__=="__main__":
    phase("candidate",run)
