"""仅标准库，从逐 b 组矩独立复算。"""
import csv
import math
import json
import sys
import hashlib
from pathlib import Path
from statistics import fmean as avg
from collections import defaultdict

ROOT=Path(__file__).resolve().parents[1]
F=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"reports/039"
K=(64,128,192,256,384,512,1024,2000)
R=("Orig","Ratio","Plug","P99")
units={"cifar10":(24,25),"qnli":(18,19)}
B=range(512)
errors=[0.,0.]
tests=0


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def seal(x):
    return hashlib.sha256((json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()).hexdigest()


def check(t,**wanted):
    global tests
    for key,y in wanted.items():
        tests+=1
        x=t[key]
        if isinstance(y,str):
            assert x==y,(key,x,y)
        else:
            j=int(key.endswith("pct") or key=="root")
            d=abs(float(x)-y)
            assert d<=(1e-10 if j else 1e-13),(key,x,y)
            errors[j]=max(errors[j],d)


def read(name,folder=F):
    with (folder/(name+".csv")).open(newline="",encoding="utf8") as fp:
        yield from csv.DictReader(fp)


def index(name,keys,n,folder=F):
    rows=list(read(name,folder))
    d={tuple(t[k] for k in keys.split()):t for t in rows}
    assert len(d)==len(rows)==n,name
    return d


def stat(d,ids):
    n=len(d)
    a=avg(d)
    se=math.sqrt(math.fsum((x-a)**2 for x in d)/(n-1)/n)
    l,h=a-3*se,a+3*se
    return dict(n=n,delta=a,mcse=se,lower=l,upper=h,
                sign="positive" if l>0 else "negative" if h<0 else "uncertain",
                neg=sum(x<0 for x in d),pos=sum(x>0 for x in d),ties=d.count(0),
                minimum=min(d),maximum=max(d),min_b=ids[d.index(min(d))],max_b=ids[d.index(max(d))])


def moment(a):
    e=[avg(x[0] for x in col) for col in a]
    bias=avg(t*t for t in e)
    mse=avg(avg(x[1] for x in col) for col in a)
    s=avg(avg(x[0]**2 for x in col) for col in a)
    return dict(mse=mse,signed=avg(e),rmse=math.sqrt(mse),bias2=bias,between=s-bias,within=mse-s)


def compare(t,a,b):
    v,w=moment(a),moment(b)
    d=[avg(x[i][1]-y[i][1] for x,y in zip(a,b)) for i in B]
    info=stat(d,B)
    verdict="unchanged" if a==b else "harm" if info["lower"]>0 else "improve" if info["upper"]<0 else "uncertain"
    check(t,**info,verdict=verdict,rmse_left=v["rmse"],rmse_right=w["rmse"],
          change_pct=100*(v["rmse"]/w["rmse"]-1) if w["rmse"] else "NA",
          **{"d_"+k:v[k]-w[k] for k in ("bias2","between","within")})
    return d,info


def reversal(data):
    table=index("leave_one","kind omitted k",105)
    decisions=[]
    for kind,j in [("none",-1)]+[("block",j) for j in range(32)]+[("unit",24),("unit",25)]:
        ids=[i for i in B if kind!="block" or i//16!=j]
        diff=[]
        for k in ("64","2000"):
            diff.append([avg(data[64,int(k),3,"Orig",u][i][1]-data[64,int(k),2,"Orig",u][i][1]
                      for u in (24,25) if u!=j or kind!="unit") for i in ids])
        a,b=diff
        sa,sb=stat(a,ids),stat(b,ids)
        dec="confirm" if (sa["upper"]<0<sb["lower"]) else "refute" if sa["lower"]>0 or sb["upper"]<0 else "insufficient"
        decisions.append(dec)
        for k,s in zip(("64","2000","2000-64"),(sa,sb,stat([y-x for x,y in zip(a,b)],ids))):
            check(table[kind,str(j),k],**s,decision=dec)
    return dict(decision=decisions[0],changes=sum(x!=decisions[0] for x in decisions))


def history():
    old=ROOT/"reports/038"
    f=index("forecast","bank attr m score k",128)
    mtab=index("mae","bank attr m score",16)
    comp=index("components","bank attr config",16,old)
    frozen={(t["bank"],t["attr"],str(t["m"]),t["score"],str(t["k"])):t for t in lock["forecast"]}
    assert len(frozen)==128
    for t in read("replica",old):
        if t["unit"]!="all" or t["score"] not in ("Ratio","Orig"):
            continue
        bank,attr,m,s=t["bank"],t["attr"],int(t["m"]),t["score"]
        key=bank,attr,str(m),s
        col="F" if s=="Orig" else "mult_Ratio"
        a,b=(float(comp[bank,attr,f"{m}x{r}"][col]) for r in (2,3))
        d=float(t["delta"])
        gap=b*b-a*a
        A=gap*(m*m-3)/(m*(m-1)*(m-2))
        root=A/(A/2000-d) if A/2000!=d else -1
        if not 1<=root<=2000:
            root="NA"
        truth=float(summary[bank,attr,str(m),"all",s,"2000"]["delta"])
        mae=defaultdict(list)
        for k in K:
            x=key+(str(k),)
            u=f[x]
            y=float(summary[bank,attr,str(m),"all",s,str(k)]["delta"])
            h=(2000-k)/(2000*k)
            models=dict(pred=d+h*A,constant=d,ordinary=d+h*gap/(m-1),slope=h*A)
            for row in (u,frozen[x]):
                check(row,D=d,A=A,root=root,**models)
            check(u,actual=y,slope_error=y-truth-h*A)
            for name,value in models.items():
                check(u,**{"err_"+name:y-value,"hit_"+name:int((y>0)==(value>0) and (y<0)==(value<0))})
                if k<2000:
                    mae[name].append(abs(y-value))
        check(mtab[key],anchor_error=truth-d,**{k:avg(v) for k,v in mae.items()})
    table=index("transfer","source bank attr m",16)
    for src,rows in (("038",read("repeat",old)),("039",read("components"))):
        parts=defaultdict(list)
        for t in rows:
            o,l,h,u,w=[float(t[k]) for k in ("Orig","Ratio","H","theta","theta_H")]
            inv=lambda v:2*math.sin(math.pi*v/6)
            x,e=u-w,inv(o)-inv(h)
            z=e-x
            parts[t["bank"],t["attr"],t["m"],t["r"]].append((x*x,2*x*z,z*z,(o-h)**2-e*e,(o-h)**2,o,l,inv(o)))
        for b,a,m in set(k[:3] for k in parts):
            p,q=[[avg(col) for col in zip(*parts[b,a,m,r])] for r in ("2","3")]
            vals=[y-x for x,y in zip(p[:5],q[:5])]+[100*(y/x-1) if x else "NA" for x,y in zip(p[5:],q[5:])]
            check(table[src,b,a,m],**dict(zip("x2 cross z2 bridge total Orig_pct Ratio_pct inverse_pct".split(),vals)))


def verify(bank,attr):
    us=units[bank]
    data=defaultdict(lambda:[None]*512)
    seen=set()
    for row in read("repeat_"+bank+"_"+attr):
        m,k,r,u,i=[int(row[key]) for key in ("m","k","r","unit","b")]
        idx=m,k,r,u,i
        assert idx not in seen and i in B and u in us and k in K and r in (2,3) and m in (32,64)
        seen.add(idx)
        ref=refs[bank,attr,str(u),str(i),str(k)]
        h=float(ref["H"])
        check(row,bank=bank,attr=attr,H=h,groups=1 if k==2000 else 64)
        check(ref,groups=int(row["groups"]))
        check(row,P99=.99*float(row["Orig"]))
        for rule in R:
            y=float(row[rule])
            e,l=float(row["err_"+rule]),float(row["loss_"+rule])
            check(row,**{"err_"+rule:y-h})
            assert e*e-1e-14<=l<=float(row["maxerr_"+rule])**2+1e-14
            if k==2000:
                z=components[bank,attr,str(u),str(i),str(m),str(r)]
                check(z,H=h,**{rule:y})
                check(row,**{"loss_"+rule:(y-h)**2})
            data[m,k,r,rule,u][i]=e,l
    assert len(seen)==32768
    if (bank,attr)==("cifar10","P"):
        assert reversal(data)==doc["primary"]
    for m in (32,64):
        for unit in ("all",*us):
            def fetch(k,r,s):
                return [data[m,k,r,s,u] for u in (us if unit=="all" else [unit])]
            for s in R:
                curve=[]
                vec=[]
                base=bank,attr,str(m),str(unit),s
                for k in K:
                    key=base+(str(k),)
                    a,b=fetch(k,3,s),fetch(k,2,s)
                    for r,z in (("3",a),("2",b)):
                        check(risk[key+(r,)],**moment(z))
                    d,info=compare(summary[key],a,b)
                    curve.append(info)
                    vec.append(d)
                    if unit=="all" and s=="Ratio":
                        for p,q,w in [(3,2,"Orig")]+[(r,r,w) for r in (2,3) for w in ("Orig","Plug","P99")]:
                            compare(comps[key+(str(p),str(q),w)],fetch(k,p,s),fetch(k,q,w))
                if unit!="all":
                    continue
                for k,d in zip(K,vec):
                    check(incr[base+(str(k),)],**stat([x-y for x,y in zip(d,vec[-1])],B))
                turns=[]
                for j in range(1,8):
                    a,b=curve[j-1]["delta"],curve[j]["delta"]
                    if (a<0<b) or (a>0>b):
                        turns.append(f"{K[j-1]}-{K[j]} "+("up" if a<0 else "down"))
                neg=max((k for k,x in zip(K,curve) if x["upper"]<0),default=0)
                pos=min((k for k,x in zip(K,curve) if k>neg>0 and x["lower"]>0),default=0)
                check(cross[base],intervals="|".join(turns) or "NA",last_negative=str(neg or "NA"),next_positive=str(pos or "NA"))


if __name__=="__main__":
    assert __debug__
    doc=json.loads((F/"checks.json").read_bytes())
    lock=doc["frozen"]
    assert not doc["failed"] and seal(lock)==doc["lock_sha256"] and seal(doc["tests"])==lock["tests"]
    for p,h in doc["files"].items():
        assert sha(F/p)==h,p
    for p,h in lock["history"].items():
        assert sha(ROOT/p)==h,p
    for p,h in {**lock["scripts"],**lock["dependencies"]}.items():
        assert sha(ROOT/"tools"/p)==h,p
    assert sha(ROOT/"reports/039/TASK.md" if (ROOT/"reports/039/TASK.md").exists() else ROOT/"CODEX_NEXT.md")==lock["task"]
    assert sha(F/"history.txt")==lock["appendix"]
    for phase in ("candidate","reference"):
        a=doc[phase]
        assert not a["failed"] and seal(a)==doc[phase+"_sha256"] and a["lock"]==seal(lock)
        for bank in units:
            b=a["done"][bank]
            assert len(b["blocks"])==32 and b["binding"]["inputs"]==seal(doc["inputs"][bank])
            assert b["binding"]["prior"]==(None if phase=="candidate" else seal(doc["candidate"]))
    for t in index("endpoints","bank attr unit b config",80).values():
        for k in ("author","ordinary","integral","prefix"):
            assert 0<=float(t[k])<=(1e-9 if k=="integral" else 1e-11)
    refs=index("reference","bank attr unit b k",32768)
    components=index("components","bank attr unit b m r",16384)
    base="bank attr m unit score"
    summary=index("summary",base+" k",768)
    risk=index("risk",base+" k r",1536)
    comps=index("comparison",base+" k left_r right_r right",448)
    incr=index("increment",base+" k",256)
    cross=index("crossings",base,32)
    for b,a in [("cifar10","P"),("cifar10","E"),("qnli","P"),("qnli","Tn")]:
        verify(b,a)
    history()
    print(dict(checks=tests,ordinary=errors[0],percent_or_root=errors[1],primary=doc["primary"]))
