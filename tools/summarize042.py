"""标准库独立复算。只从已发布的表、任务和源码读取。"""
import json
import csv
import math
import sys
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import fmean,stdev,pvariance

D=Path(sys.argv[1]) if len(sys.argv)>1 else Path("reports/042")
count=0
worst=0.
CFG=((50,2),(50,3),(200,2),(200,3))
N=range(512)

def equal(x,y):
    global count,worst
    count+=1
    if isinstance(y,float):
        d=abs(float(x)-y)
        assert d<=1e-11,(x,y)
        worst=max(worst,d)
    else:
        assert str(x)==str(y),(x,y)

def seal(data):
    return sha256((json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()).hexdigest()

def rows(name,folder=D):
    with (folder/(name+".csv")).open(encoding="utf8",newline="") as f:
        yield from csv.DictReader(f)

def public():
    doc=json.loads((D/"checks.json").read_bytes())
    lock=doc["frozen"]
    assert doc["lock"]==seal(lock) and lock["scripts"]==lock["tests"]["scripts"]
    for f,h in doc["files"].items():
        assert sha256((D/f).read_bytes()).hexdigest()==h,f
    for f,h in lock["scripts"].items():
        assert sha256((Path("tools")/f).read_bytes()).hexdigest()==h,f
    for f,h in lock["inputs"].items():
        if f.startswith("runs/"):
            continue
        p=Path(f)
        if f=="CODEX_NEXT.md" and Path("reports/042/TASK.md").exists():
            p=Path("reports/042/TASK.md")
        assert sha256(p.read_bytes()).hexdigest()==h,p
    gate=doc["input_checks"]["gate"]
    assert gate["lock"]==doc["lock"] and doc["input_checks"]["mean30"]
    t=gate["before_load_ns"]
    assert gate["sealed_ns"]<=t
    for stage in ("replay","candidate","reference"):
        z=doc["time_ns"][stage]
        assert t<=z["start"]<=z["end"]
        t=z["end"]
    assert doc["candidate"]["previous"]==seal(doc["known"])
    assert doc["reference"]["previous"]==seal(doc["candidate"])
    for name,n in (("known",20),("candidate",32),("reference",32)):
        assert len(set(doc[name]["blocks"]))==n and doc[name]["lock"]==doc["lock"]
    assert lock["budget"]["reads"]==[100,150,400,600] and doc["rebuild_identical"] and not doc["missing"]
    assert len(lock["blocks"])==32 and doc["groups"]==dict(candidate=133120,reference=33280,reference_keys=1024)
    audit={(int(t["b"]),t["config"],int(t["k"])):t for t in rows("audit")}
    assert len(audit)==20 and len(list(rows("audit")))==20
    for b in (0,511):
        for c in ("50x2","50x3","200x2","200x3","H"):
            for k in (64,2000):
                a=audit[b,c,k]
                assert 0<=float(a["author"])<=1e-11
                if c!="H":assert 0<=float(a["plug"])<=1e-11
    equal(doc["max_author"],max(float(t["author"]) for t in audit.values()))
    equal(doc["max_plug"],max(float(t["plug"]) for t in audit.values() if t["config"]!="H"))
    return doc

def known(doc):
    ref={}
    errs=defaultdict(dict)
    for t in rows("replay"):
        i,m,r=[int(t[k]) for k in ("b","m","r")]
        assert (m,r) in CFG and 0<=i<200 and i not in errs[m,r]
        h=float(t["H"])
        assert ref.setdefault(i,h)==h
        err=float(t["Orig"])-h
        equal(t["err_Orig"],err)
        errs[m,r][i]=err
    assert len(ref)==200 and all(len(errs[k])==200 for k in CFG)
    metrics={(x["m"],x["r"],x["metric"]):x for x in doc["known"]["metrics"]}
    assert len(metrics)==14
    anchors={(x["m"],x["r"]):x["values"] for x in doc["frozen"]["anchors"]}
    largest=0.
    for m,r in (*CFG,(300,20)):
        if m==300:
            items=zip(("mean","sd"),doc["frozen"]["reference"],(fmean(ref.values()),stdev(ref.values())))
        else:
            v=list(errs[m,r].values())
            y,a,s=math.sqrt(fmean(x*x for x in v)),fmean(v),stdev(v)
            equal(y*y,a*a+199/200*s*s)
            items=zip(("rmse","bias","sd"),anchors[m,r],(y,a,s))
        for key,expected,val in items:
            t=metrics[m,r,key]
            equal(t["actual"],val)
            equal(t["known"],expected)
            equal(t["diff"],val-expected)
            largest=max(largest,abs(val-expected))
    assert largest<=1e-8
    equal(doc["known"]["max_abs"],largest)
    h={int(x["k"]):float(x["delta"]) for x in rows("summary",Path("reports/041"))
       if (x["bank"],x["attr"],x["left"],x["right"])==("cifar10","E","COrig","AOrig")}
    pred={}
    for t in doc["frozen"]["predictions"]:
        m,k=t["m"],t["k"]
        d=anchors[m,3][0]**2-anchors[m,2][0]**2
        fixed=d if k==2000 else d+48*(h[64]-h[2000])/m
        equal(t["pred"],fixed)
        pred[m,k]=fixed
    assert len(pred)==4
    return pred

def rebuild():
    data={}
    ref={}
    for t in rows("repeat"):
        i,m,r,k,j=[int(t[n]) for n in ("b","m","r","k","groups")]
        key=i,m,r,k
        assert key not in data and i in N and (m,r) in CFG and k in (64,2000) and j==(64 if k==64 else 1)
        u={n:float(v) for n,v in t.items()}
        assert all(math.isfinite(v) for v in u.values())
        a=tuple(v for n,v in u.items() if n=="H" or n.startswith("H_"))
        assert ref.setdefault((i,k),a)==a
        for rule in ("Orig","Plug"):
            e,l=u["err_"+rule],u["loss_"+rule]
            equal(e,u[rule]-u["H"])
            assert 0<=l<=4+1e-11 and l>=e*e-1e-11 and abs(e)<=u["abs_"+rule]+1e-11
            assert u["abs_"+rule]**2<=l+1e-11 and l<=u["max_abs_"+rule]**2+1e-11
            if k==2000:
                equal(l,e**2)
                equal(u["abs_"+rule],abs(e))
        for prefix,fm in (("",m),("H_",300)):
            for n in "floor equal clip x_ties y_ties x_tied y_tied small rank_clip bridge bad fallback plug_clip".split():
                if prefix+n in u:
                    assert u[prefix+n].is_integer() and u[prefix+n]>=0
            if j!=1:continue
            s,p,tau,w=[u[prefix+n] for n in ("s","p","theta","W")]
            clip=lambda v:max(-1.,min(1.,v))
            def link(f):
                return (6/math.pi)*math.asin(clip(2*math.sin(math.pi*clip(s)/6)*f)/2)
            f=tau/p if abs(p)>1e-12 else 1.
            equal(u["H" if prefix else "Orig"],link(f))
            if not prefix:
                c=w*(fm-3)/(fm-1)
                back=abs(p)<=1e-12 or not 0<=c<1
                equal(u["fallback"],float(back))
                equal(u["Plug"],link(f if back else (1-c)**(-.5)))
        data[key]=u
    assert len(data)==4096 and len(ref)==1024 and sum(z["groups"] for z in data.values())==133120
    return data

def stats(x,ids=N):
    d=fmean(x)
    se=stdev(x)/math.sqrt(len(ids))
    return dict(n=len(ids),delta=d,mcse=se,lo=d-3*se,hi=d+3*se,
                negative=sum(z<0 for z in x),positive=sum(z>0 for z in x),ties=x.count(0.),
                minimum=min(x),maximum=max(x),b_min=ids[x.index(min(x))],b_max=ids[x.index(max(x))])

def direction(a,b):
    if a["hi"]<0<b["lo"]:return "confirm"
    if a["lo"]>0 or b["hi"]<0:return "refute"
    return "insufficient"

def sub(x,y):
    return [u-v for u,v in zip(x,y,strict=True)]

def audit(data,pred):
    output=defaultdict(list)
    def add(name,**v):output[name].append(v)
    both=[]
    for m in (50,200):
        gaps={}
        for k in (64,2000):
            losses={}
            for rule in ("Orig","Plug"):
                comp={}
                for r in (2,3):
                    def values(n):return [data[i,m,r,k][n+"_"+rule] for i in N]
                    l,e,ab=map(values,("loss","err","abs"))
                    losses[r,rule]=l
                    v=[(w-z*z)/(1-1/64) if k==64 else 0. for w,z in zip(l,e)]
                    comp[r]=dict(Vq=v,C=sub(l,v),mean=fmean(e),squared=fmean(e)**2,
                                 variance=pvariance(e),mae=fmean(ab),rmse=math.sqrt(fmean(l)))
                a,b=comp[2],comp[3]
                d=sub(losses[3,rule],losses[2,rule])
                gaps[k,rule]=d
                meta=dict(m=m,k=k,rule=rule)
                add("summary",**meta,rmse2=a["rmse"],rmse3=b["rmse"],mae2=a["mae"],mae3=b["mae"],
                    pct=(b["rmse"]/a["rmse"]-1)*100 if a["rmse"] else "NA",**stats(d))
                for name in ("Vq","C"):
                    add("mechanism",**meta,term=name,r2=fmean(a[name]),r3=fmean(b[name]),**stats(sub(b[name],a[name])))
                if k==2000:
                    for name in ("mean","squared","variance"):
                        add("full",m=m,rule=rule,term=name,r2=a[name],r3=b[name],delta=b[name]-a[name])
                    equal(fmean(d),b["variance"]-a["variance"]+b["squared"]-a["squared"])
            p,q=[sub(losses[r,"Plug"],losses[r,"Orig"]) for r in (2,3)]
            j=sub(p,q)
            for term,z in (("J",j),("P2",p),("P3",q)):
                add("calibration",m=m,k=k,term=term,**stats(z))
            both.append(dict(m=m,k=k,both=stats(j)["lo"]>0>stats(q)["hi"],
                             reversal=stats(gaps[k,"Orig"])["lo"]>0>stats(gaps[k,"Plug"])["hi"]))
        for rule in ("Orig","Plug"):
            x,y=gaps[64,rule],gaps[2000,rule]
            add("endpoints",m=m,rule=rule,**stats(sub(y,x)))
            sg=lambda v:int(v>0)-int(v<0)
            for u in (-1,0,1):
                for v in (-1,0,1):
                    add("signs",m=m,rule=rule,small=u,full=v,count=sum(sg(a)==u and sg(b)==v for a,b in zip(x,y)))
        x,y=gaps[64,"Orig"],gaps[2000,"Orig"]
        a,b=pred[m,64],pred[m,2000]
        for target,z,f in (("64",x,a),("2000",y,b),("constant64",x,b),("64-2000",sub(x,y),a-b)):
            add("forecast",m=m,target=target,prediction=f,actual=fmean(z),abs_error=abs(fmean(z)-f),
                **stats([s-f for s in z]))
        if m==50:
            primary=direction(stats(x),stats(y))
            changed=0
            for block in range(32):
                ids=[i for i in N if i//16!=block]
                v=[stats([z[i] for i in ids],ids) for z in (x,y)]
                verdict=direction(*v)
                changed+=verdict!=primary
                for k,w in zip((64,2000),v):
                    add("leave_one",block=block,k=k,decision=verdict,**w)
        else:
            control=max(stats(x)["hi"],stats(y)["hi"])<0
    for name,expected in output.items():
        for row,t in zip(rows(name),expected,strict=True):
            assert set(row)==set(t)
            for k,v in t.items():
                equal(row[k],v)
    return dict(primary=primary,control=control,changed=changed,calibration=both)

if __name__=="__main__":
    assert __debug__
    doc=public()
    pred=known(doc)
    decision=audit(rebuild(),pred)
    assert doc["decisions"]==decision
    print(decision)
    print("fields",count,"max_abs",worst)
