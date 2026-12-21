"""候选与互斥参考的逐组配对。只保留公开复核所需的矩和计数。"""
import json
import numpy as np
from freeze041 import (B, CHUNK, J, Ks, CONFIG, OUT, SIZE, seal, check, digest, confirm,
                       frozen, get_plan, read)
from predict041 import receipt, checkpoint, binding
from score041 import fields, RULES, FLAGS, COUNTS, COLS

def aggregate(a,h):
    # b,config,unit,group,field
    A=dict(zip(fields(False),np.moveaxis(a,-1,0),strict=True))
    H=dict(zip(fields(True),np.moveaxis(h,-1,0),strict=True))
    v={}
    avg=lambda x:x.mean(-1)
    v["H"]=avg(H["Orig"])
    for name in RULES:
        e=A[name]-H["Orig"]
        v[name]=avg(A[name])
        v["err_"+name]=avg(e)
        v["loss_"+name]=avg(e*e)
        v["maxerr_"+name]=abs(e).max(-1)
    v["g2"]=avg((A["Ratio"]-A["Plug"])**2)
    check(np.array_equal(A["Half"],(A["Ratio"]+A["Plug"])/2) and
          abs(v["loss_Half"]-(v["loss_Ratio"]+v["loss_Plug"])/2+v["g2"]/4).max()<1e-11,"Half")
    for p,x,flags,cols in (("",A,FLAGS,COLS),("H_",H,FLAGS[:3],COLS[:-1])):
        for n in flags+COUNTS:
            v[p+n]=x[n].sum(-1)
        for n in cols:
            v[p+n]=avg(x[n])
        v[p+"min_abs_p"]=abs(x["p"]).min(-1)
        v[p+"max_abs_F"]=abs(x["F"]).max(-1)
    return np.stack(np.broadcast_arrays(*v.values()),-1),list(v)


def chunk(bank,rows,ca,ref,write=False):
    path=OUT/f"pair_{bank}_{rows[0,0]:04d}.json"
    binary=path.with_suffix(".npy")
    key=dict(bank=bank,plan=seal(rows.tolist()),previous=seal(ref),lock=ref["lock"],
             blocks=[z["done"][bank]["blocks"][int(rows[0,0])//CHUNK] for z in (ca,ref)])
    if not path.exists():
        check(write,"missing pair")
        panels=[]
        audits=[]
        for s,doc,expected in zip(["candidate","reference"],[ca,ref],key["blocks"]):
            bind=doc["done"][bank]["binding"]
            block,code=checkpoint(OUT,s,bind,rows)
            check(code==expected,"sealed block")
            configs=CONFIG if s=="candidate" else ["H"]
            panels.append(np.stack([[i["out"][c]["vals"] for c in configs] for i in block]))
            for i in block:
                for c in configs:
                    for j,res in enumerate(i["out"][c]["audits"]):
                        audits.append(dict(bank=bank,attr=bind["attrs"][j//2],unit=bind["units"][j%2],
                                           b=i["b"],config=c,**res))
        mats=[]
        for k in range(len(Ks)):
            a,names=aggregate(*(x[...,k*J:(k+1)*J,:] for x in panels))
            mats.append(a)
        mat=np.stack(mats,-2)
        with path.with_suffix(".tmp").open("wb") as f:
            np.save(f,mat,allow_pickle=False)
        path.with_suffix(".tmp").replace(binary)
        doc=dict(key=key,fields=names,audit=audits,sha=digest(binary))
        confirm(path,dict(doc=doc,hash=seal(doc)))
    rec=json.loads(path.read_bytes())
    doc=rec["doc"]
    check(seal(doc)==rec["hash"] and doc["key"]==key and digest(binary)==doc["sha"],"pair drift")
    arr=np.load(binary,allow_pickle=False)
    check(arr.shape==(CHUNK,5,len(ca["done"][bank]["binding"]["attrs"])*2,10,len(doc["fields"]))
          and np.isfinite(arr).all(),"pair coverage")
    return arr,doc,rec["hash"]


def verify(lock,write=False):
    ca,ref=[receipt(k,lock) for k in ("candidate","reference")]
    done={}
    for bank in ref["done"]:
        plan,_=get_plan(bank)
        check(ca["done"][bank]["binding"]==binding(bank,lock) and
              ref["done"][bank]["binding"]==binding(bank,lock,seal(ca)),"pair source")
        done[bank]=[chunk(bank,plan[i:i+CHUNK],ca,ref,write)[2] for i in range(0,B,CHUNK)]
    rec=dict(previous=seal(ref),blocks=done)
    if write:
        confirm(OUT/"pair.json",rec)
    check(read("pair.json")==rec,"pair")
    return ca,ref,rec

if __name__=="__main__":
    lock=frozen()
    verify(lock,True)
    print("pair",seal(verify(lock)[2]))
