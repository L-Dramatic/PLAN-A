"""分块操作与候选入口。输入验证在读取正式数组之前完成。"""
import json
import time
import numpy as np
from freeze038 import (OUT,B,CHUNK,Q,SIZE,BANKS,CONFIG,check,frozen,inputs,read,
                       confirm,seal,digest,sha,get_plan,unpack,structure)
from score038 import score


def select(x,y,mask,first,m,r):
    j=mask[:m]
    chosen=np.sort(first[j,:r],axis=1)
    return x[:,j],np.ascontiguousarray(y[chosen.T,j])


def candidate(x,y,row,end):
    R,M,q=y.shape
    mask,first=unpack(row,M)
    counts=structure(mask,first,R)
    out={}
    for cfg,(m,r) in CONFIG.items():
        xx,ma=select(x,y,mask,first,m,r)
        if end is not None:
            order,ix=end
            raw=np.stack([y[sorted(ix[p,:r]),p] for p in order[:m]],axis=1)
            check(np.array_equal(ma,raw) and np.array_equal(xx,x[:,order[:m]]),"selection")
        vals,audits=score(xx,ma,endpoint=end is not None)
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
    cfg=CONFIG if stage=="candidate" else {"H":(SIZE[bank][1],SIZE[bank][0]-5)}
    n=len(bind["attrs"])*len(bind["units"])
    name=f"{stage}_{bank}_{rows[0,0]:04d}"
    path=folder/(name+".json")
    key=dict(bind=bind,stage=stage,shape=[len(rows),len(cfg),n,Q],plan=sha(rows))
    if not path.exists():
        check(worker is not None,"missing "+name)
        data=dict(key=key,items=[worker(row) for row in rows])
        confirm(path,dict(data=data,sha256=seal(data)))
    doc=json.loads(path.read_bytes())
    data=doc["data"]
    check(key==data["key"] and seal(data)==doc["sha256"],"block drift")
    items=data["items"]
    check([i["b"] for i in items]==rows[:,0].tolist(),"block coverage")
    for item in items:
        check(set(item["out"])==set(cfg),"config")
        for k,(m,r) in cfg.items():
            z=item["out"][k]
            check(len(z["vals"])==n and len(z["audits"])==(n if item["b"] in (0,B-1) else 0)
                  and all((v["m"],v["r"])==(m,r) for v in z["vals"]),"shape")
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


def recover(lock,plan,ends,x,y):
    """复核首锁及全部 QNLI 断点。仅重做端点审计，均分逐位相同才接收。"""
    old=OUT.with_name("report038_failed1")
    load=lambda name:json.loads((old/(name+".json")).read_bytes())
    first,prior=load("lock"),load("candidate")
    check(seal(first)==lock["initial_lock"]==prior["lock"] and seal(prior)==lock["first_candidate"],"old seals")
    check({k for k,v in first.items() if v!=lock[k]}=={"tests","scripts"},"unchanged design")
    check({k for k,v in first["scripts"].items() if v!=lock["scripts"][k]}==
          {"audit038.py","freeze038.py","predict038.py"},"unchanged scoring")
    bank="qnli"
    src=prior["done"][bank]
    prev=src["binding"]
    info=load(bank)
    check(prev["inputs"]==seal(info) and prev["lock"]==seal(first) and
          dict(info,lock=seal(lock))==read(bank+".json"),"same inputs")
    data={}
    for i in range(0,B,CHUNK):
        items,h=checkpoint(old,"candidate",prev,plan[i:i+CHUNK])
        check(h==src["blocks"][i//CHUNK],"old block")
        for z in items:
            b=z["b"]
            if b in ends:
                current=candidate(x,y,plan[b],ends[b])
                check(all(current["out"][k]["vals"]==z["out"][k]["vals"] for k in CONFIG),"endpoint drift")
                z=current
            data[b]=z
    check(len(data)==B,"recovered")
    confirm(OUT/"recovery.json",dict(first=seal(first),candidate=seal(prior),bank=bank,
            blocks=src["blocks"],original_time=load("candidate_qnli_time"),endpoints=[0,B-1]))
    return lambda row:data[int(row[0])]


def run(bank,lock,plan,ends,previous):
    x,y,_=inputs(bank,lock)
    if bank=="qnli" and OUT.with_name("report038_failed1").exists():
        return sealed("candidate",binding(bank,lock),plan,recover(lock,plan,ends,x,y))
    return sealed("candidate",binding(bank,lock),plan,lambda row:candidate(x,y,row,ends.get(int(row[0]))))


if __name__=="__main__":
    phase("candidate",run)
