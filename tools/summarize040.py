"""只读公开文件。按 039 的组矩和 040 的交叉矩复算，完全使用标准库。"""
import csv
import json
import hashlib
import math
import sys
from statistics import fmean as avg
from pathlib import Path
from collections import defaultdict

ROOT=Path(__file__).resolve().parents[1]
PUB=ROOT/"reports/039"
F=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"reports/040"
B=range(512)
K=(64,128,192,256,384,512,1024,2000)
H=("H0","Hout","Hrand")
NAMES=("Orig","Ratio","Plug","P99")
AXES=[s+str(r) for r in (2,3) for s in NAMES]
PAIR=[(s+str(3),s+str(2)) for s in NAMES]+[(a+str(r),b+str(r)) for r in (2,3)
      for a,b in (("Ratio","Orig"),("Plug","Orig"),("Ratio","Plug"),("Ratio","P99"))]
UNITS={"cifar10":(24,25),"qnli":(18,19)}
CASES=[("cifar10","P"),("cifar10","E"),("qnli","P"),("qnli","Tn")]
N=0
WORST=0.


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seal(o):
    return hashlib.sha256((json.dumps(o,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()).hexdigest()


def read(name,folder=F):
    with (folder/(name+".csv")).open(encoding="utf8",newline="") as f:
        yield from csv.DictReader(f)


def index(name,fields,n,folder=F):
    tab={}
    keys=fields.split()
    for row in read(name,folder):
        key=tuple(row[k] for k in keys)
        assert key not in tab,(name,key)
        tab[key]=row
    assert len(tab)==n,(name,len(tab))
    return tab


def test(t,**expected):
    global N,WORST
    for key,y in expected.items():
        x=t[key]
        N+=1
        if isinstance(y,str):
            assert x==y,(key,x,y)
        else:
            q=abs(float(x)-y)
            assert q<=1e-11,(key,x,y,q)
            WORST=max(WORST,q)


def ci(d,ids=None):
    n=len(d)
    a=avg(d)
    se=math.sqrt(math.fsum((x-a)**2 for x in d)/((n-1)*n))
    z=dict(delta=a,mcse=se,lower=a-3*se,upper=a+3*se)
    if ids is not None:
        z.update(n=n,neg=sum(x<0 for x in d),pos=sum(x>0 for x in d),ties=d.count(0.),
                 minimum=min(d),maximum=max(d),min_b=ids[d.index(min(d))],max_b=ids[d.index(max(d))],
                 sign="negative" if a+3*se<0 else "positive" if a-3*se>0 else "uncertain")
    return z


def compare(row,losses,ids=B,unit=None):
    pairs=losses if unit is None else losses[unit::2]
    if len(ids)<512:
        pairs=[losses[2*b+u] for b in ids for u in (0,1)]
    x,y=zip(*pairs)
    a,b=math.sqrt(avg(x)),math.sqrt(avg(y))
    delta=[p-q for p,q in pairs]
    d=delta if unit is not None else [(p+q)*.5 for p,q in zip(delta[::2],delta[1::2])]
    info=ci(d,ids)
    test(row,**info,verdict="improve" if info["upper"]<0 else "harm" if info["lower"]>0 else
         "unchanged" if not any(delta) else "uncertain",rmse_left=a,rmse_right=b,change_pct=100*(a/b-1) if b else "NA")
    return d,info


def leave(endpoints):
    tab=index("leave_one","kind omitted k",70)
    decisions=[]
    for kind,j in [("none",-1),("unit",24),("unit",25)]+[("block",i) for i in range(32)]:
        ids=[i for i in B if kind!="block" or i//16!=j]
        side=[]
        for k in (64,2000):
            row=tab[kind,str(j),str(k)]
            _,z=compare(row,endpoints[k],ids,25-j if kind=="unit" else None)
            side.append(z)
        x,y=side
        result="confirm" if x["upper"]<0<y["lower"] else "refute" if x["lower"]>0 or y["upper"]<0 else "insufficient"
        for k in ("64","2000"):
            test(tab[kind,str(j),k],decision=result)
        decisions.append(result)
    test(doc["primary"],decision=decisions[0],changes=sum(d!=decisions[0] for d in decisions))


def paired(v):
    return [(x+y)*.5 for x,y in zip(v[::2],v[1::2])]


def moves(base,k,idx,values,diff):
    a,b=PAIR[idx]
    for new,old in ((1,0),(2,0),(1,2)):
        row=movement[base+(str(k),a,b,H[new],H[old])]
        g,t,g2,t2,gt=zip(*(v[idx,new,old] for v in values))
        dg,dt=avg(g),avg(t)
        rg,rt=math.sqrt(avg(g2)),math.sqrt(avg(t2))
        a0=avg(diff[old,idx])
        y=[v-w for v,w in zip(diff[new,idx],diff[old,idx])]
        assert all(abs(z+2*cross)<=1e-11 for z,cross in zip(y,paired(gt)))
        assert abs(avg(y))<=2*rg*rt+1e-11
        test(row,mean_g=dg,mean_t=dt,rms_g=rg,rms_t=rt,mean_gt=avg(gt),location=-2*dg*dt,
             covariance=-2*avg(z-x*y+(x-dg)*(y-dt) for x,y,z in zip(g,t,gt)),bound=2*rg*rt,
             min_rms=abs(a0)/(2*rg) if rg else "NA",uniform=a0/(2*dg) if dg else "NA",**ci(y))


def predict(base,z,obs,old):
    d,s,x,h,c=zip(*z)
    bad=sum(q is None for q in s)
    if not bad:
        assert not any(h)
    zero=[0.]*1024
    v=[a+b for a,b in zip(s,x)] if not bad else zero
    methods={"zero":zero,"old":[old]*1024,"score":s,"cov":v,"curve":c}
    for target,names in [("total",list(methods)),("C",["zero","curve"]),("Vq",list(methods)[:-1])]:
        for name in names:
            key=base+(target,name)
            errors=[]
            for k in K:
                t=forecast[key+(str(k),)]
                w=obs[k,target]
                test(t,actual=avg(w),invalid=bad)
                if bad:
                    test(t,forecast="NA",delta="NA",lower="NA",upper="NA",mcse="NA")
                    continue
                T=(2000-k)/(2000*k)
                beta=methods[name]
                if name=="curve" and target=="total":
                    beta=[i+j for i,j in zip(c,v)]
                y=paired([a+T*b for a,b in zip(zero if target=="Vq" else d,beta)])
                err=[r-p for r,p in zip(w,y)]
                test(t,forecast=avg(y),**ci(err))
                if k<2000:
                    errors.append(abs(avg(err)))
            test(mae[key],invalid=bad,mae=avg(errors) if errors else "NA")

def reconstruct(bank,attr):
    ulist=UNITS[bank]
    old={}
    for row in read("repeat_"+bank+"_"+attr,PUB):
        key=tuple(int(row[f]) for f in ("b","unit","m","k","r"))
        assert key not in old
        test(row,groups=1 if key[3]==2000 else 64,bank=bank,attr=attr)
        old[key]=tuple((float(row["err_"+a]),float(row["loss_"+a]),float(row[a])) for a in NAMES)
    assert len(old)==32768
    data={}
    for t in read("moment_"+bank+"_"+attr):
        key=tuple(int(t[f]) for f in ("b","unit","m","k"))
        assert key not in data
        test(t,bank=bank,attr=attr)
        data[key]={k:float(v) for k,v in t.items() if k not in ("bank","attr")}
    assert len(data)==16384
    for m in (32,64):
        base=(bank,attr,str(m))
        obs=defaultdict(dict)
        curves=defaultdict(list)
        coeff=defaultdict(list)
        ends={}
        for k in reversed(K):
            left,right=defaultdict(list),defaultdict(list)
            details=[]
            for b in B:
                for u in ulist:
                    key=b,u,m,k
                    v=data[key]
                    previous=old[key+(2,)]+old[key+(3,)]
                    mu=0.,v["out"],v["rand"]
                    sq=0.,v["out2"],v["rand2"]
                    cross=[[0.]*8]+[[v[p+"_"+n] for n in AXES] for p in ("out","rand")]
                    assert all(y>=x*x-1e-11 for x,y in zip(mu,sq))
                    assert abs(v["out_rand"])<=math.sqrt(sq[1]*sq[2])+1e-11
                    for j in range(3):
                        stats=[]
                        for n,(x,y,_) in enumerate(previous):
                            loss=y+sq[j]-2*cross[j][n]
                            mean=x-mu[j]
                            assert loss>=mean**2-1e-11
                            if k==2000:
                                assert abs(loss-mean**2)<=1e-11
                            var=(loss-mean**2)*64/63 if k!=2000 else 0.
                            stats.append((loss,var))
                        for n,(a,bb) in enumerate(PAIR):
                            (x,y),(r,s)=stats[AXES.index(a)],stats[AXES.index(bb)]
                            left[j,n].append((x,r))
                            if n<4:
                                right[j,n].append(y-s)
                        if k==2000:
                            cf=components[base+(str(u),str(b),H[j])]
                            test(cf,D=stats[4][0]-stats[0][0])
                            flag=int(cf["invalid"])
                            assert flag in (0,1,2)
                            coeff[j].append([float(cf["D"])]+[None if flag else float(cf[f]) for f in ("As","Ax","AH","Ac")])
                            if j and not flag and coeff[0][-1][1] is not None:
                                assert coeff[j][-1][1]==coeff[0][-1][1]
                    info={}
                    for n,field in ((0,"g2_replica"),(8,"g2_ratio_orig"),(10,"g2_ratio_plug")):
                        a,bb=map(AXES.index,PAIR[n])
                        g=previous[a][2]-previous[bb][2]
                        assert v[field]>=g*g-1e-11
                        for j,l in ((1,0),(2,0),(1,2)):
                            s2=sq[j]+sq[l]-(2*v["out_rand"] if l else 0.)
                            gt=cross[j][a]-cross[l][a]-cross[j][bb]+cross[l][bb]
                            info[n,j,l]=g,mu[j]-mu[l],v[field],s2,gt
                    details.append(info)
            diff={}
            if base==("cifar10","P","64") and k in (64,2000):
                ends[k]=left[1,0]
            for j,ref in enumerate(H):
                for n,ab in enumerate(PAIR):
                    k0=base+(ref,)+ab
                    q=k0+(str(k),)
                    table=summary if n<4 else comps
                    d,interval=compare(table[q],left[j,n])
                    diff[j,n]=d
                    if n>=4:
                        continue
                    curves[k0].append((k,d,interval))
                    var=paired(right[j,n])
                    c=[x-y for x,y in zip(d,var)]
                    if k==2000:
                        obs[j][n,"Cfull"]=c
                    if n==0:
                        obs[j][k,"total"]=d
                        obs[j][k,"Vq"]=var
                        obs[j][k,"C"]=c
                    for what,values in [("Vq",var),("C",c),("C_minus_Q",[x-y for x,y in zip(c,obs[j][n,"Cfull"])]),
                                        ("slope",[x/(1/k-1/2000) for x in var] if k!=2000 else [])]:
                        test(mechanism[q+(what,)],**(ci(values) if values else dict.fromkeys(("delta","upper","lower","mcse"),"NA")))
            for idx in (0,8,10):
                moves(base,k,idx,details,diff)
        if ends:
            leave(ends)
        for j in range(3):
            predict(base+(H[j],),coeff[j],obs[j],old_slope[base])
        for q,c in curves.items():
            c.reverse()
            changes=[]
            for (i,_,l),(j,_,r) in zip(c,c[1:]):
                if l["delta"]<0<r["delta"]:
                    changes.append(f"{i}-{j} up")
                elif r["delta"]<0<l["delta"]:
                    changes.append(f"{i}-{j} down")
            last=max((k for k,_,s in c if s["upper"]<0),default=0)
            nxt=next((k for k,_,s in c if k>last>0 and s["lower"]>0),0)
            test(crossings[q],intervals="|".join(changes) or "NA",last_negative=str(last or "NA"),next_positive=str(nxt or "NA"))
            sign=lambda x:(x>0)-(x<0)
            counts=defaultdict(int)
            for x,y in zip(c[0][1],c[-1][1]):
                counts[str(sign(x)),str(sign(y))]+=1
            for a in ("-1","0","1"):
                for b in ("-1","0","1"):
                    test(signs[q+(a,b)],count=counts[a,b])
    print(bank,attr,N,WORST)

if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable asserts")
    doc=json.loads((F/"checks.json").read_bytes())
    lock=doc["frozen"]
    assert seal(lock)==doc["lock_sha256"] and seal(doc["tests"])==lock["tests"]
    assert sha(F/"source.json")==lock["source"] and sha(F/"history.txt")==doc["tests"]["history"]
    src=json.loads((F/"source.json").read_bytes())
    for name,h in doc["files"].items():
        assert sha(F/name)==h,name
    for name,h in {**lock["scripts"],**lock["dependencies"],**doc["delivery"]}.items():
        assert sha(ROOT/"tools"/name)==h,name
    task=ROOT/"reports/040/TASK.md"
    assert sha(task if task.exists() else ROOT/"CODEX_NEXT.md")==lock["task"]
    for p,h in lock["pins"].items():
        if p.startswith("runs/"):
            continue
        if p=="reports/039/REPORT.md":
            assert sha(ROOT/p)==lock["archived_link"]
            assert hashlib.sha256((ROOT/p).read_bytes().replace(b"](TASK.md)",b"](../../CODEX_NEXT.md)")).hexdigest()==h
        else:
            assert sha(ROOT/p)==h,p
    c=json.loads((PUB/"checks.json").read_bytes())
    assert lock["prior"]==[seal(c[k]) for k in ("frozen","candidate","reference")]
    previous=lock["source"]
    for stage in ("predict","pair"):
        block=doc["phases"][stage]
        x=block["doc"]
        assert block["sha256"]==seal(x) and x["stage"]==stage and x["prior"]==previous and x["lock"]==seal(lock)
        previous=seal(x)
        for bank in UNITS:
            assert len(x["blocks"][bank])==32
    for bank,totals in (("cifar10",[12851,25808]),("qnli",[13817,27544])):
        s=src[bank]
        assert s["source"]==c["inputs"][bank] and s["keys"]==65536 and s["max_abs"]<=1e-11
        assert s["totals"]==totals==list(map(sum,zip(*s["overlap"]))) and len(s["overlap"])==512
        assert s["mask"]==c["frozen"]["inputs"][bank]["plan"] and s["queries"]==c["frozen"]["inputs"][bank]["queries"]
        for stage in ("candidate","reference"):
            assert s["blocks"][stage]==c[stage]["done"][bank]["blocks"]
        diag=index("reference_"+bank,"attr unit b H k",32768)
        for row in diag.values():
            test(row,groups=1 if row["k"]=="2000" else 64,bank=bank)
            assert row["H"] in H[1:] and int(row["unit"]) in UNITS[bank] and (bank,row["attr"]) in CASES
            assert 0<=int(row["b"])<512 and int(row["k"]) in K
            assert float(row["H_min"])<=float(row["H_mean"])+1e-11<=float(row["H_max"])+2e-11
        del diag
    for row in index("audit","bank attr unit b panel",112).values():
        for k in ("means","author","ordinary","prefix","derivative","integral"):
            assert 0<=float(row[k])<=(1e-9 if k=="integral" else 1e-11)
    assert all(v<=1e-11 for v in doc["max_moment_or_full_error"].values())
    base="bank attr m "
    match=base+"H left right "
    summary=index("summary",match+"k",768)
    comps=index("comparison",match+"k",1536)
    mechanism=index("mechanism",match+"k component",3072)
    movement=index("movement",base+"k left right new old",576)
    crossings=index("crossings",match,96)
    signs=index("signs",match+"small full",864)
    # One paired coefficient per key. r is differenced, not another key.
    components=index("coefficients",base+"unit b H",4*2*2*512*3)
    assert doc["invalid"]==sum(int(v["invalid"])!=0 for v in components.values())
    forecast=index("forecast",base+"H target method k",2112)
    mae=index("mae",base+"H target method",264)
    old_slope={}
    legacy=index("legacy",base+"k",64)
    for row in read("forecast",PUB):
        if row["score"]=="Orig":
            idx=row["bank"],row["attr"],row["m"]
            test(legacy[idx+(row["k"],)],**{k:row[k] for k in ("D","A","pred")})
            old_slope[idx]=float(row["A"])
            assert lock["slopes"]["_".join(idx)]==old_slope[idx]
    for bank,attr in CASES:
        reconstruct(bank,attr)
    print(dict(primary=doc["primary"],fields=N,max_abs=WORST))
