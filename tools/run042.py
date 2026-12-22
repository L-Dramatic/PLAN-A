"""先复现 200 次边际结果。新配对流将候选和参考分开封存。"""
import time
import math
import numpy as np
from freeze042 import (OUT,CFG,REF,OLD,read,confirm,check,inputs,seal,frozen,arrayhash,
                       paired42,replay42,selection)
from score042 import score

def block(path,key,work=None):
    if not path.exists():
        check(work is not None,"checkpoint missing")
        data=dict(key=key,rows=work())
        confirm(path,dict(data=data,sha256=seal(data)))
    import json
    doc=json.loads(path.read_bytes())
    check(doc["data"]["key"]==key and doc["sha256"]==seal(doc["data"]),"checkpoint drift")
    return doc["data"]["rows"],doc["sha256"]

def compare(rows):
    stats=[]
    def record(m,r,label,known,val):
        stats.append(dict(m=m,r=r,metric=label,known=known,actual=float(val),diff=float(val-known)))
    for m,r in CFG:
        a=[item for item in rows if (item["m"],item["r"])==(m,r)]
        check([v["b"] for v in a]==list(range(200)),"replay coverage")
        e=np.array([v["Orig"]-v["H"] for v in a])
        vals=[math.sqrt(np.mean(e*e)),e.mean(),e.std(ddof=1)]
        check(abs(vals[0]**2-vals[1]**2-199/200*vals[2]**2)<1e-15,"variance identity")
        for n,h,v in zip(("rmse","bias","sd"),OLD[m,r],vals):
            record(m,r,n,h,v)
    h=np.array([x["H"] for x in rows if x["m"]==50 and x["r"]==2])
    check(all(x["H"]==h[x["b"]] for x in rows),"common reference")
    record(300,20,"mean",REF[0],h.mean())
    record(300,20,"sd",REF[1],h.std(ddof=1))
    return stats

def replay(lock,x=None,y=None):
    plans=[list(replay42(m,r)) for m,r in CFG]
    rows=[]
    hashes=[]
    def orig(a,t):
        return score(a,t)["groups"]["Orig"][0]
    for i in range(0,200,10):
        def work():
            batch=[]
            for b in range(i,i+10):
                ref=plans[0][b][1]
                h=orig(x,y[ref])
                for (m,r),plan in zip(CFG,plans):
                    j,h2,p,s=plan[b]
                    check(b==j and np.array_equal(ref,h2),"replay split")
                    a=orig(x[p],y[np.ix_(s,p)])
                    batch.append(dict(b=b,m=m,r=r,H=h,Orig=a,err_Orig=a-h))
            return batch
        key=dict(lock=seal(lock),plan=lock["plans"][0],start=i,inputs=seal(read("inputs")))
        batch,code=block(OUT/f"old_{i:03}.json",key,work if x is not None else None)
        rows.extend(batch)
        hashes.append(code)
        if x is not None and (i+10)%50==0:
            print("replay",i+10,flush=True)
    metrics=compare(rows)
    worst=max(abs(z["diff"]) for z in metrics)
    doc=dict(lock=seal(lock),blocks=hashes,metrics=metrics,max_abs=worst)
    if x is not None:
        confirm(OUT/"replay.json",doc)
        print("14 replay checks",worst,flush=True)
    check(len(metrics)==14 and worst<=1e-8 and doc==read("replay"),"replay failed")
    return rows

def phase(lock,stage,x=None,y=None):
    isref=stage=="reference"
    prev=seal(read("candidate" if isref else "replay"))
    codes=[]
    for i in range(0,512,16):
        key=dict(lock=seal(lock),inputs=seal(read("inputs")),stage=stage,start=i,
                 plan=lock["blocks"][i//16],previous=prev)
        def work():
            records=[]
            for b in range(i,i+16):
                ref,rows,seeds,q=paired42(b)
                audit=b in (0,511)
                if isref:
                    scores={"H":score(x,y[ref],q,False,audit)}
                else:
                    scores={}
                    for m,r in CFG:
                        p,s=rows[:m],seeds[:r]
                        selection(ref,p,s)
                        scores[f"{m}x{r}"]=score(x[p],y[np.ix_(s,p)],q,True,audit)
                records.append(dict(b=b,plan=arrayhash(b,ref,rows,seeds,q),scores=scores))
            return records
        batch,code=block(OUT/f"{stage}_{i:03}.json",key,work if x is not None else None)
        check([v["b"] for v in batch]==list(range(i,i+16)) and
              seal([v["plan"] for v in batch])==key["plan"],"plan binding")
        codes.append(code)
        if x is not None and (i+16)%128==0:
            print(stage,i+16,flush=True)
        yield batch
    doc=dict(lock=seal(lock),previous=prev,blocks=codes)
    if x is not None:
        confirm(OUT/(stage+".json"),doc)
    check(read(stage)==doc,"phase seal")

def main():
    lock=frozen()
    x,y=inputs(lock)
    for stage in ("replay","candidate","reference"):
        start=time.time_ns()
        if stage=="replay":
            replay(lock,x,y)
            replay(lock)
        else:
            for args in ((x,y),()):
                for batch in phase(lock,stage,*args):
                    pass
        if not (OUT/(stage+"_time.json")).exists():
            confirm(OUT/(stage+"_time.json"),dict(start=start,end=time.time_ns()))

if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        import traceback
        confirm(OUT/f"failure_{time.time_ns()}.json",dict(error=type(exc).__name__,trace=traceback.format_exc()))
        raise
