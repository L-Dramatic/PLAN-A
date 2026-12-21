"""候选阶段。分块验证工具在后续阶段只读使用。"""
import json
import time
import tracemalloc
import numpy as np
from freeze036 import (OUT,CONFIG,SIZE,BANKS,B,Q,CHUNK,check,confirm,digest,frozen,get_plan,
                       inputs,read,save,seal,sha,unpack,structure)
from score036 import candidate,direct,audit,reduce_scores


def select(x,y,mask,ix,m,r):
    j = mask[:m]
    return (unit[j] for unit in x),y[ix[j,:r],j[:,None]]


def predict(x,y,row,endpoint=None):
    R,M,q = y.shape
    mask,ix = unpack(row,M)
    counts = structure(mask,ix,R)
    values,items = [],[]
    for m,r in CONFIG.values():
        v,info = candidate(*select(x,y,mask,ix,m,r))
        if endpoint is not None:
            order,full = endpoint
            j = order[:m]
            raw = np.stack([y[full[p,:r],p] for p in j])
            expected = direct(np.take(x,j,axis=1),raw)
            err = audit(v,info,expected)
        else:
            err = None
        reduced,meta = reduce_scores(v,m,r,len(x))
        if endpoint is not None:
            alt,control = reduce_scores(expected[0],m,r,len(x))
            err = max(err,audit(reduced,meta,(alt,control)))
        items.append(dict(stats=info,audit=err,calibration=meta))
        values.append(reduced)
    return np.stack(values),dict(b=int(row[0]),counts=counts,items=items)


def checkpoint(folder,stage,bind,rows,shape,producer=None):
    name = f"{stage}_{bind['bank']}_{int(rows[0,0]):04d}"
    path,meta = folder/(name+".npy"),folder/(name+".json")
    key = dict(bind=bind,stage=stage,shape=list(shape),plan=sha(rows))
    if not meta.exists():
        check(not path.exists() and producer is not None,"missing or partial "+name)
        pairs = [producer(row) for row in rows]
        scores = np.stack([v for v,_ in pairs])
        with path.open("xb") as f:
            np.save(f,scores,allow_pickle=False)
        data = dict(key=key,items=[t for _,t in pairs],digest=digest(path))
        save(meta,dict(data=data,sha256=seal(data)))
    obj = json.loads(meta.read_bytes())
    data = obj["data"]
    check(seal(data)==obj["sha256"] and key==data["key"] and digest(path)==data["digest"],"binding")
    scores = np.load(path,allow_pickle=False)
    check(scores.shape==shape and scores.dtype==np.float64 and np.isfinite(scores).all()
          and (abs(scores)<=1).all() and [t["b"] for t in data["items"]]==rows[:,0].tolist(),"coverage")
    return scores,data["items"],obj["sha256"]


def binding(bank,lock):
    receipt = read(bank+".json")
    check(receipt["lock"]==seal(lock),"inputs")
    return dict(bank=bank,lock=seal(lock),files=seal(lock["inputs"][bank]),
                config=[[a,m,r] for a,(m,r) in CONFIG.items()],inputs=seal(receipt),scripts=seal(lock["scripts"]),attrs=receipt["attrs"],units=receipt["units"],
                dimensions=lock["inputs"][bank]["dimensions"])


def chunks(stage,bind,rows,producer=None):
    n = len(bind["attrs"])*len(bind["units"])
    shape = (CHUNK,len(CONFIG),7,n) if stage=="candidate" else (CHUNK,n,Q)
    check(len(rows)==B and np.array_equal(rows[:,0],np.arange(B)),"missing b")
    for j in range(0,B,CHUNK):
        yield checkpoint(OUT,stage,bind,rows[j:j+CHUNK],shape,producer)
        if producer is not None and (j+CHUNK)%512==0:
            print(stage,bind["bank"],j+CHUNK,flush=True)


def sealed(stage,bind,rows,producer=None):
    hashes = [h for _,_,h in chunks(stage,bind,rows,producer)]
    check(len(hashes)==B//CHUNK==len(list(OUT.glob(stage+"_"+bind["bank"]+"_*.npy"))),"block count")
    return dict(binding=bind,blocks=hashes)


def run_bank(bank,lock):
    rows,ends = get_plan(bank)
    x,y,_ = inputs(bank,lock)
    bind = binding(bank,lock)
    def one(row):
        return predict(x,y,row,ends.get(int(row[0])))
    receipt = sealed("candidate",bind,rows,one)
    check(receipt==sealed("candidate",bind,rows),"reread")
    return receipt


def phase(stage,worker):
    lock = frozen()
    out = OUT/(stage+".json")
    done,failed = {},{}
    for bank in BANKS:
        start,cpu = time.perf_counter(),time.process_time()
        tracemalloc.start()
        try:
            done[bank] = worker(bank,lock)
        except (ArithmeticError,OSError,ValueError,AssertionError,IndexError,KeyError,FloatingPointError) as exc:
            failed[bank] = type(exc).__name__
            print(bank,"incomplete",exc)
        finally:
            timer = OUT/f"{stage}_{bank}_time.json"
            if not timer.exists():
                save(timer,dict(cpu=time.process_time()-cpu,seconds=time.perf_counter()-start,
                     peak_bytes=tracemalloc.get_traced_memory()[1]))
            tracemalloc.stop()
    receipt = dict(lock=seal(lock),done=done,failed=failed)
    confirm(out,receipt)
    confirm(out.with_suffix(".sha256.json"),dict(sha256=seal(receipt)))
    check(digest(out)==read(stage+".sha256.json")["sha256"],"phase")
    print(stage,seal(receipt),list(done),failed)


def load_seal(stage,lock):
    receipt = read(stage+".json")
    check(receipt["lock"]==seal(lock) and seal(receipt)==digest(OUT/(stage+".json"))==
          read(stage+".sha256.json")["sha256"],"phase drift")
    return receipt


if __name__=="__main__":
    phase("candidate",run_bank)
