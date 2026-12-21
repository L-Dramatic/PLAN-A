"""独立复算。不导入实验模块，只读取公开文件。"""
import csv
import json
import math
import sys
from statistics import fmean as mean
from collections import defaultdict
from pathlib import Path
from hashlib import sha256

D=Path(sys.argv[1]) if len(sys.argv)>1 else Path("reports/041")
K=(64,128,160,192,224,256,384,512,1024,2000)
OLD=[k for k in K if k not in (160,224)]
R=("Orig","Ratio","Plug","P99","Half")
N=range(512)
total=0
largest=0.
def rows(name,root=D):
    with (root/(name+".csv")).open(encoding="utf8",newline="") as f:
        yield from csv.DictReader(f)

def eq(x,y):
    global total,largest
    total+=1
    if isinstance(y,str) or isinstance(y,int):
        assert str(x)==str(y),(x,y)
    else:
        d=abs(float(x)-y)
        assert d<=1e-11,(x,y,d)
        largest=max(d,largest)

def test(row,**values):
    for k,t in values.items():
        eq(row[k],t)

def seal(x):
    return sha256((json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()).hexdigest()

def verify():
    doc=json.loads((D/"checks.json").read_bytes())
    lock=doc["frozen"]
    assert seal(lock)==doc["lock"] and seal(doc["tests"])==lock["tests"]
    assert lock["scripts"]==doc["tests"]["scripts"]
    for p,h in doc["files"].items():
        assert sha256((D/p).read_bytes()).hexdigest()==h,p
    assert doc["files"]["history.txt"]==lock["appendix"]
    task=Path("reports/041/TASK.md")
    assert sha256((task if task.exists() else Path("CODEX_NEXT.md")).read_bytes()).hexdigest()==lock["task"]
    for p,h in lock["scripts"].items():
        assert sha256((Path("tools")/p).read_bytes()).hexdigest()==h,p
    assert lock["budget"]["reads"]==[64,96,96,144,192] and lock["groups"]["Ks"]==list(K)
    assert doc["pair"]["previous"]==seal(doc["reference"])
    for b in ("cifar10","qnli"):
        src=doc["inputs"][b]
        g=src["gate"]
        assert g["lock"]==doc["lock"] and g["first_read_gate_ns"]>=g["lock_ns"]
        assert src["collisions"]==[0,0,0] and src["matched"] and not src["failed"]
        assert len(set(doc["pair"]["blocks"][b]))==32
        for stage,prior in (("candidate",None),("reference",seal(doc["candidate"]))):
            rec=doc[stage]["done"][b]
            v=rec["binding"]
            assert len(set(rec["blocks"]))==32 and v["prior"]==prior
            assert v["inputs"]==seal(src) and v["lock"]==doc["lock"]==doc[stage]["lock"]
    return lock["forecast"]


def history():
    root=Path("reports/040")
    cf=defaultdict(list)
    losses={}
    for r in rows("coefficients",root):
        if r["H"]=="Hout":
            assert int(r["invalid"])==0
            for v in ("D","As","Ax","Ac"):
                cf[r["bank"],r["attr"],int(r["m"]),v].append(float(r[v]))
    assert len(cf)==32 and all(len(v)==1024 for v in cf.values())
    for r in rows("summary",root):
        if r["H"]=="Hout":
            for z in ("left","right"):
                losses[r["bank"],r["attr"],int(r["m"]),int(r["k"]),r[z]]=float(r["rmse_"+z])**2
    assert len(losses)==512
    for b,a in sorted({(z[0],z[1]) for z in cf}):
        for k in K:
            def coef(v,w=1/3):
                return w*mean(cf[b,a,32,v])+(1-w)*mean(cf[b,a,64,v])
            def risk(m,r,n):
                i=max(t for t in OLD if t<=k)
                j=min(t for t in OLD if t>=k)
                w=1 if i==j else (1/k-1/j)/(1/i-1/j)
                return w*losses[b,a,m,i,r+n]+(1-w)*losses[b,a,m,j,r+n]
            t=1/k-1/2000
            d=coef("D")
            s=coef("As")+coef("Ax")
            inv=1/2000-d/s if s else -1
            z=dict(bank=b,attr=a,k=k,D=d,A=s,root=1/inv if 1/2000<inv<1/64 else "",
                   main=d+t*s,constant=d,simple=d+t*coef("As"),
                   linear_m=coef("D",.5)+t*(coef("As",.5)+coef("Ax",.5)),
                   curve=d+t*(s+coef("Ac")))
            for r in R[:-1]:
                o=risk(32,r,"2")
                x=(o+2*risk(64,r,"2"))/3
                y=risk(32,r,"3")
                z.update({r+"_A0":x-o,r+"_B0":y-o,r+"_BA":y-x,
                          r+"_direct":(y+2*risk(64,r,"3"))/3-x})
            yield z


def stats(x,ids=N):
    n=len(ids)
    d=mean(x)
    se=math.sqrt(math.fsum((u-d)**2 for u in x)/(n*(n-1)))
    return dict(delta=d,n=n,se=se,lo=d-3*se,hi=d+3*se,neg=sum(u<0 for u in x),pos=sum(u>0 for u in x),
                tie=x.count(0.),minimum=min(x),maximum=max(x),b_min=ids[x.index(min(x))],b_max=ids[x.index(max(x))])

def diff(x,y):
    return [a-b for a,b in zip(x,y,strict=True)]

def contrast(x,y,ids=N):
    l,r=math.sqrt(mean(x)),math.sqrt(mean(y))
    return dict(**stats(diff(x,y),ids),rmse_left=l,rmse_right=r,
                left_vs_right_pct=100*(l/r-1) if r else "NA",right_vs_left_pct=100*(r/l-1) if l else "NA")

def sign(x):
    return int(x>0)-int(x<0)
def decision(d,e,reverse=False):
    u,v=(-d["hi"],-d["lo"]) if reverse else (d["lo"],d["hi"])
    if u>0 and e["lo"]>0:return "confirm"
    if v<0 or e["hi"]<0:return "refute"
    return "insufficient"

def audit(b,a,units,pre):
    def table(name):
        return (r for r in rows(name) if (r["bank"],r["attr"])==(b,a))
    loss=defaultdict(lambda:[0.]*512)
    var=defaultdict(lambda:[0.]*512)
    seen=set()
    refs={}
    diag=defaultdict(lambda:defaultdict(int))
    for row in table("repeat_"+b+"_"+a):
        c,k,i,u=row["config"],int(row["k"]),int(row["b"]),int(row["unit"])
        key=c,k,i,u
        assert key not in seen and c in "OABCF" and k in K and i in N and u in units
        seen.add(key)
        j=1 if k==2000 else 64
        eq(row["groups"],j)
        h=float(row["H"])
        ref=tuple(v for n,v in row.items() if n=="H" or n.startswith("H_"))
        assert refs.setdefault((k,i,u),ref)==ref
        f=lambda n:float(row[n])
        assert all(math.isfinite(f(n)) for n in row if n not in ("config","bank","attr"))
        eq(row["Half"],(f("Ratio")+f("Plug"))/2)
        eq(row["P99"],.99*f("Orig"))
        eq(row["loss_Half"],.5*(f("loss_Ratio")+f("loss_Plug"))-.25*f("g2"))
        if j==1:
            for p in ("","H_"):
                clip=lambda v:max(-1.,min(1.,v))
                factor=f(p+"theta")/f(p+"p") if abs(f(p+"p"))>1e-12 else 1.
                eq(row[p+"F"],factor)
                def link(g):
                    return 6/math.pi*math.asin(clip(2*g*math.sin(math.pi*clip(f(p+"s"))/6))/2)
                eq(row["H" if p else "Orig"],link(factor))
                if not p:
                    m=dict(O=32,A=48,B=32,C=48,F=64)[c]
                    z=(m-3)/(m-1)*f("W")
                    back=not 0<=z<1 or abs(f("p"))<=1e-12
                    eq(f("fallback"),float(back))
                    eq(row["Plug"],link(factor if back else 1/math.sqrt(1-z)))
                    eq(row["Ratio"],link(factor if back else factor*f("scale")))
            eq(row["g2"],(f("Ratio")-f("Plug"))**2)
        for r in R:
            v=f("loss_"+r)
            e=f("err_"+r)
            eq(e,f(r)-h)
            assert v>=0 and v+1e-12>=e*e and v<=f("maxerr_"+r)**2+1e-12
            if j==1:eq(v,e*e)
            loss[c+r,k][i]+=v/2
            if r=="Orig":loss[c+str(u),k][i]=v
            if j>1:var[c+r,k][i]+=(v-e*e)*32/63
        for pref in (["","H_"] if c=="O" else [""]):
            g=diag["H" if pref else c,k]
            g["min_abs_p"]=min(g.get("min_abs_p",math.inf),f(pref+"min_abs_p"))
            g["max_abs_F"]=max(g["max_abs_F"],f(pref+"max_abs_F"))
            for n in "small bad fallback rank_clip bridge_Orig bridge_Ratio bridge_Plug floor equal clip x_ties y_ties x_tied y_tied".split():
                if pref+n in row:
                    count=f(pref+n)
                    assert count>=0 and count.is_integer()
                    g[n]+=int(count)
                else:g[n]="NA"
    assert len(seen)==51200 and len(refs)==10240
    for r in table("diagnostics"):
        test(r,**diag.pop((r["config"],int(r["k"]))))
    assert not diag
    outcomes={}
    def V(row,k):
        return loss[row["left"],k],loss[row["right"],k]
    def delta(row,k):
        return diff(*V(row,k))
    for name,size in (("summary",200),("comparison",370)):
        count=0
        for r in table(name):
            k=int(r["k"])
            key=r["left"],r["right"],k
            assert key not in outcomes
            result=contrast(*V(r,k))
            test(r,**result)
            outcomes[key]=result
            count+=1
        assert count==size
    def val(r,pair,k):
        return outcomes[pair[0]+r,pair[1]+r,k]
    for rec in table("decision"):
        r=rec["rule"]
        for k in K:
            for x,y,z in zip(*[diff(loss[p[0]+r,k],loss[p[1]+r,k]) for p in ("BA","BO","AO")]):
                eq(x,y-z)
        test(rec,BA=decision(val(r,"BA",64),val(r,"BA",2000)),
             CA=decision(val(r,"CA",64),val(r,"CA",2000),True),
             small_A_B_O=int(val(r,"BA",64)["lo"]>0 and val(r,"BO",64)["hi"]<0),
             full_A_O_B=int(val(r,"AO",2000)["hi"]<0 and val(r,"BO",2000)["lo"]>0))
    for r in table("mechanism"):
        x,y,k=r["left"],r["right"],int(r["k"])
        v=diff(var[x,k],var[y,k])
        test(r,**stats(v if r["term"]=="Vq" else diff(delta(r,k),v)))
    for r in table("endpoints"):
        test(r,**stats(diff(delta(r,2000),delta(r,64))))
    for r in table("signs"):
        sj=int(r["small"]),int(r["full"])
        eq(r["count"],sum((sign(x),sign(y))==sj for x,y in zip(delta(r,64),delta(r,2000))))
    for r in table("crossings"):
        v={k:outcomes[r["left"],r["right"],k] for k in K}
        def direction(k):
            return "neg" if v[k]["hi"]<0 else "pos" if v[k]["lo"]>0 else "unclear"
        neg=max((k for k in K if direction(k)=="neg"),default=0)
        pos=next((k for k in K if neg and k>neg and direction(k)=="pos"),"NA")
        cross="|".join(f"{k}-{l}" for k,l in zip(K,K[1:]) if v[k]["delta"]*v[l]["delta"]<0)
        test(r,small=direction(64),full=direction(2000),intervals=cross or "NA",last_negative=neg or "NA",
             next_positive=pos,zero="|".join(str(k) for k in K if not v[k]["delta"]) or "NA")
    errors={}
    for r in table("forecast"):
        n,k=r["model"],int(r["k"])
        rule=n.split("_")[0]
        if rule not in R:rule="Orig"
        pair={"A0":"AO","B0":"BO","BA":"BA"}.get(n.split("_")[-1],"CA")
        test(r,left=pair[0]+rule,right=pair[1]+rule)
        x=delta(r,k)
        y=pre[b,a,k][n]
        match=int(sign(mean(x))==sign(y))
        test(r,forecast=y,actual=mean(x),match=match,**stats([z-y for z in x]))
        errors[n,k]=abs(mean(x)-y),match
    assert len(errors)==210
    for r in table("mae"):
        ks=dict(new=[160,224],old=OLD,small=K[:-1],full=[2000],all=K)[r["part"]]
        v,m=zip(*(errors[r["model"],k] for k in ks))
        test(r,n=len(ks),mae=mean(v),matches=sum(m))
    if (b,a)==("cifar10","P"):
        changes=0
        main=decision(val("Orig","BA",64),val("Orig","BA",2000))
        for r in table("leave_one"):
            drop=r["drop"]
            idx=[j for j in N if drop!="block" or j//16!=int(r["key"])]
            suffix=str(sum(units)-int(r["key"])) if drop=="unit" else "Orig"
            ends={k:contrast(*[[loss[c+suffix,k][j] for j in idx] for c in "BA"],idx) for k in (64,2000)}
            d=decision(*ends.values())
            changes+=int(r["k"]=="64" and d!=main)
            test(r,keep=suffix,decision=d,**ends[int(r["k"])])
        for r in table("fixed"):
            ks=OLD if r["k"]=="equal8" else [int(r["k"])]
            def avg(c):
                return [mean(loss[c if c!="Hard" else ("FPlug" if k<256 else "FRatio"),k][i] for k in ks) for i in N]
            test(r,**contrast(avg("FHalf"),avg(r["right"])))
        print("primary",main,"deletion changes",changes)
    print(b,a,len(seen),len(refs),total,largest,flush=True)


if __name__=="__main__":
    frozen=verify()
    pre={}
    for rec,r,p in zip(frozen,rows("predictions"),history(),strict=True):
        test(r,**p)
        assert all(r[n]==("" if v is None else str(v)) for n,v in rec.items())
        pre[p["bank"],p["attr"],p["k"]]=rec
    assert len(pre)==40
    for name,size in dict(audit=96,diagnostics=240,decision=20,mechanism=800,endpoints=228,
                          signs=2052,crossings=228,forecast=840,mae=420,leave_one=70,fixed=27).items():
        assert len(list(rows(name)))==size,name
    for a in ("P","E"):
        audit("cifar10",a,[26,27],pre)
    for a in ("P","Tn"):
        audit("qnli",a,[18,19],pre)
    print("verified",total,"max abs",largest)
