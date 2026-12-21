"""只读 039 收据、块、物理计划和源数组。"""
import csv
import json
import numpy as np
from hashlib import sha256
import freeze039 as old
from freeze039 import ROOT,B,CHUNK,Q,J,Ks,SIZE,CONFIG,UNITS,check,digest,seal,confirm,queries,unpack
from predict039 import binding,checkpoint,receipt
from score039 import RULES,fields

OUT=ROOT/"runs/report040"
PUB=ROOT/"reports/039"
PINS={
    "reports/039/TASK.md": "77d3769e687d9c7ffaa66ce50cdf1e8863b6bc6fd660e3d5a1fa3d96343742ef",
    "reports/039/REPORT.md": "68378d89bb80134d872b8817f4fd3082882c7d4dd8760470eaf064303c4f4aa8",
    "reports/039/checks.json": "67a17f2e9345472acc43f0be3c9d938bcf72fb4f2f66feb2561ac0ab25d69fcb",
    "reports/039/summary.csv": "5167d019716cf7f4e97f8e63f7a6a3c249835ae2a645e3662eec5901963d8b3f",
    "reports/039/forecast.csv": "bb4b37e2e0bb63ef7819c28ec8c54a82d85bc2311559a6b3475088d1fbb18374",
    "reports/039/components.csv": "1132a793a17f629a09910cf5b44be8a84c291cab1f27272de3acd83811e7145f",
    "reports/039/reference.csv": "6dfc43389f18d46e4b8102dc90c8bbb2907bc475b8912e1fb36b726ca2435e56",
    "reports/039/repeat_cifar10_E.csv": "e5f0e0a809f37de7140f4b88bea38fd4b0c8677a9319b1cb0b0c68e0172020ce",
    "reports/039/repeat_cifar10_P.csv": "334fdbc82587b3810d97c223080b6e19ffea7aee9dd36065a6bfb887a684e220",
    "reports/039/repeat_qnli_P.csv": "ac6f65b10e8a63411c88557e2f248c996ed0d5efbddfd4b4bd733592bc08f28d",
    "reports/039/repeat_qnli_Tn.csv": "b96cfd846a76f7cb2d177a90622bc7536027acd75027054fb5215e1db024a3fd",
    "tools/audit039.py": "c0f58d26ef0966c13d091b50b0cd10f79bdd099ac376360e6dfb525ba6be9f53",
    "tools/evaluate039.py": "de9af868c67545219e597cb9ad51836164e2ed23c694f48055ce910ad5366502",
    "tools/freeze039.py": "1ee86b5e4449ea322cd588837d08d9f9d54ecc29674d538767d3fa686a5b9959",
    "tools/history039.py": "493f249daabe051e410b45bdb071d8164e0fcdcb5bf0c373de79ffacaea78f6c",
    "tools/metrics039.py": "cad4c703c22689fa94fc1e070812709c66780f7e972960d138a2bf46241bbb81",
    "tools/predict039.py": "e474a22b80e7a79dc52acbacf675dc43970cee5afa97b5925ee3ce4dd384b02e",
    "tools/rank039.py": "145beb9941ef244df152db7233d5e904cfbc1eb887b100429c90c25e174cd782",
    "tools/reference039.py": "4efc98d9999f521c8123ffc03c7aca218003ddeae7b560b4e625af795024d18b",
    "tools/score039.py": "8d2d249d44962bfd3b198fb293918ca7061d611c29b642aa7b6fb0d6157005ba",
    "tools/summarize039.py": "67530e4b0b8369f4095769ed0dab7c288fae507de2abae93a444428f9b17d382",
    "tools/test_shared039.py": "1507595fdad08a53b4a3ca5bee8116b6645b334fd0d15199122b2d948b9e7c44",
    "tools/rank038.cpp": "b6c8cc56143d60c053834f6f5ffb0f5fc778a16120ed08a8540bfd79feee4585",
    "runs/report015/cifar10/pool.npz": "28f4eabb9fca617ec9d45bd32fd3e95d8217acb66ec1df2ee555096fb1b620b1",
    "runs/report015/cifar10/pool_tda_ekfac.npz": "596cb9ceeb6aab0692d6a11db556c81f7008789af5ef181d6fd0e7a9afba83c3",
    "runs/report016/pool_tda_trak10.npz": "f7ad32146e22b06c07af39d33944c6dc2e15ac3c5fd3754920cf5296943dd49c",
    "runs/report023/qnli/pool.npz": "28af92131ebbbe4f6de719785944b018ef009e56266f849c730cd49e8fb96502",
    "runs/report023/qnli/pool_tda_trak5.npz": "94bd4d098131d29f3fb472bc567bd05de21ab1047cfa0e4c906a879c11cd81dd",
    "runs/report030/qnli/pool_tda_tracin.npz": "adf89927909b119cd92e6ad25eb36ae024a44c0c3b2f99a69415b4a6dd1d3fd3"
}
CHECKS=json.loads((PUB/"checks.json").read_bytes())
LOCK=CHECKS["frozen"]
HASHES="075602cf351e51f09a352e1bc2c0e88f6f606527ba2ef930a6a86bced91550bd c451a33341672e702d07ab996e044917f283f442a135b16c454aae637169aa23 4e73aa91808d3cd2ec9d60cc9e5e6186126a05e5c247ecc1298e86c23c6e4f19".split()
REFHASH=dict(cifar10="c4c7561934e5510ba2f6b30a9da514c5719e06cebd1196770143383fb21f0d79",
             qnli="364559e0184d1440cf7d19f1a0d79f6637115f6cddd8097707725d240c8e054e")
TOTALS=dict(cifar10=[12851,25808],qnli=[13817,27544])
REFS=("H0","Hout","Hrand")


def read(name):
    return json.loads((OUT/(name+".json")).read_bytes())


def verify():
    for path,h in PINS.items():
        f=ROOT/path
        if path=="reports/039/REPORT.md":
            raw=f.read_bytes()
            check(raw.count(b"](TASK.md)")==1 and sha256(raw.replace(b"](TASK.md)",b"](../../CODEX_NEXT.md)")).hexdigest()==h,"link")
        else:
            check(digest(f)==h,path)
    for k,h in CHECKS["files"].items():
        check(digest(PUB/k)==h,k)
    check(seal(old.frozen())==seal(LOCK)==HASHES[0],"lock")
    for stage,h in zip(("candidate","reference"),HASHES[1:]):
        check(seal(receipt(stage,LOCK))==seal(CHECKS[stage])==h,"phase")
    for bank in SIZE:
        check(old.read(bank+".json")==CHECKS["inputs"][bank],"old inputs")


def rows40(mask,R,b):
    M=len(mask)
    out=np.sort(mask[64:])
    rnd=np.sort(np.random.default_rng([40,R,b,0]).permutation(M)[64:])
    check(np.array_equal(np.sort(mask),np.arange(M)) and not np.isin(mask[:64],out).any()
          and len(rnd)==len(out)==M-64 and len(np.unique(rnd))==M-64,"complement")
    return out,rnd


def plan(bank):
    R,M=SIZE[bank]
    physical,ends=old.get_plan(bank)
    new=[]
    counts=[]
    for b,row in enumerate(physical):
        mask,first=unpack(row,M)
        out,rnd=rows40(mask,R,b)
        new.append(np.r_[b,out,rnd])
        counts.append([int(np.isin(mask[:m],rnd).sum()) for m in (32,64)])
        check(old.structure(mask,first,R)[-1]==0,"reads")
    new=np.asarray(new,dtype="<i8")
    check(sha256(new.tobytes()).hexdigest()==REFHASH[bank] and
          np.sum(counts,axis=0).tolist()==TOTALS[bank],"plan")
    return physical,new,ends,counts


def block(bank,physical,i):
    out=[]
    for stage,prior in (("candidate",None),("reference",HASHES[1])):
        target=CHECKS[stage]["done"][bank]
        bind=binding(bank,LOCK,prior)
        check(bind==target["binding"],"binding")
        data,h=checkpoint(old.OUT,stage,bind,physical[i:i+CHUNK])
        check(h==target["blocks"][i//CHUNK],"039 block")
        out.append(data)
    for j,(a,h) in enumerate(zip(*out,strict=True)):
        check(a["b"]==h["b"]==i+j and a["counts"]==h["counts"]==
              old.structure(*unpack(physical[i+j],SIZE[bank][1]),SIZE[bank][0]),"039 row")
    return out


def load(bank):
    # Verify receipt exists before the old input function performs its equality check.
    info=CHECKS["inputs"][bank]
    check(digest(old.OUT/(bank+".json"))==seal(info) and not info["failed"] and
          info["units"]==UNITS[bank] and len(info["attrs"])==2,"bank")
    x,y,matched=old.inputs(bank,LOCK)
    check(info==matched,"input")
    return x,y


def source(bank):
    physical,new,_,counts=plan(bank)
    info=CHECKS["inputs"][bank]
    x,y=load(bank)
    del x,y
    from corrected_lds import load_pool
    pool=load_pool(ROOT/LOCK["inputs"][bank]["paths"]["Y"])
    a=pool.subsets
    check(a.shape[0]==SIZE[bank][1] and ((a==0)|(a==1)).all(),"membership")
    keys=[v.tobytes() for v in np.packbits(a,axis=1)]
    duplicates=sum(x==y for j,x in enumerate(keys) for y in keys[:j])
    collisions=[sum(len(set(keys[j] for j in row[1:1+m]) &
                        set(keys[j] for j in other[1:len(keys)-63])) for row,other in zip(physical,new))
                for m in (32,64)]
    del pool,a
    cols=["H"]+[p+s for s in RULES for p in ("","err_","loss_","maxerr_")]
    data=np.full((B,4,4,8,len(cols)),np.nan)
    for ia,attr in enumerate(info["attrs"]):
        with (PUB/f"repeat_{bank}_{attr}.csv").open() as f:
            for t in csv.DictReader(f):
                b=int(t["b"])
                idx=(b,list(CONFIG).index(t["m"]+"x"+t["r"]),2*ia+info["units"].index(int(t["unit"])),Ks.index(int(t["k"])))
                check(np.isnan(data[idx]).all() and t["bank"]==bank and t["attr"]==attr
                      and int(t["groups"])==(1 if idx[-1]==7 else J),"key")
                data[idx]=[float(t[k]) for k in cols]
    check(np.isfinite(data).all(),"missing")
    err=0.
    for i in range(0,B,CHUNK):
        ca,h=block(bank,physical,i)
        H=np.stack([z["out"]["H"]["vals"] for z in h])[...,fields(True).index("Orig")]
        for c,cfg in enumerate(CONFIG):
            A=np.stack([z["out"][cfg]["vals"] for z in ca])
            for k in range(8):
                sl=slice(k*J,(k+1)*J)
                ref=H[...,sl]
                v=[ref.mean(-1)]
                for rule in RULES:
                    score=A[:,:,sl,fields(False).index(rule)]
                    e=score-ref
                    v.extend([score.mean(-1),e.mean(-1),(e*e).mean(-1),abs(e).max(-1)])
                err=max(err,float(abs(np.stack(v,axis=-1)-data[i:i+CHUNK,c,:,k]).max()))
    check(err<=1e-11,"old moments")
    return dict(keys=int(data[...,0].size),max_abs=err,source=info,overlap=counts,totals=TOTALS[bank],
                duplicate_pairs=duplicates,collisions=collisions,mask=old.PIN[bank],queries=old.PREFIX[bank],
                reference=REFHASH[bank],blocks={s:CHECKS[s]["done"][bank]["blocks"] for s in ("candidate","reference")})


if __name__=="__main__":
    verify()
    OUT.mkdir(exist_ok=True)
    doc={b:source(b) for b in SIZE}
    confirm(OUT/"source.json",doc)
    print(seal(doc),[{k:t[k] for k in ("keys","max_abs","duplicate_pairs","collisions")} for t in doc.values()])
