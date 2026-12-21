"""035 仅依赖标准库。核验公开表及判据，不访问本地实验缓存。"""
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
F = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"reports/035"
N = 2048
UNITS = ("10","11","12","13")
CFG = {"A400":(200,2),"A500":(250,2),"M3":(166,3),"M4":(125,4),"B500":(100,5)}
METHODS = {"cifar10":["P","S","E"],"qnli":["P","E","Tn"]}
tests = 0
errors = dict(ordinary=0.,percent=0.)


def require(ok,description):
    global tests
    tests += 1
    if not ok:
        raise ValueError(str(description))


def close(x,y,category="ordinary"):
    if x=="NA" or y=="NA":
        require(x==y,(x,y))
        return
    error = abs(float(x)-float(y))
    errors[category] = max(errors[category],error)
    require(error<(1e-10 if category=="percent" else 1e-13),(x,y,error))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seal(obj):
    return hashlib.sha256((json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()).hexdigest()


def index(name,keys,n):
    with (F/(name+".csv")).open(encoding="utf8",newline="") as f:
        rows = list(csv.DictReader(f))
    result = {tuple(x[k] for k in keys.split()):x for x in rows}
    require(len(rows)==len(result)==n,name)
    return result


def avg(v):
    return math.fsum(v)/len(v)


def variance(x):
    mu = avg(x)
    return avg([(z-mu)**2 for z in x])


def compare(row,expected):
    for key,value in expected.items():
        if isinstance(value,str):
            require(row[key]==value,(key,value,row))
        else:
            close(row[key],value,"percent" if key=="reduction" else "ordinary")


def verify():
    checks = json.loads((F/"checks.json").read_bytes())
    lock = checks["frozen"]
    require(seal(lock)==checks["lock_sha256"]=="b67491e8c0c896b1415bb19b9490f1824c470961033de08f6072eccd5c23abf9","lock")
    require(lock["tests"]==seal(checks["tests"]) and checks["tests"]["scripts"]==lock["scripts"],"tests")
    task = ROOT/"reports/035/TASK.md"
    require(lock["task"]==digest(task if task.is_file() else ROOT/"CODEX_NEXT.md"),"task")
    for path,value in lock["history"].items():
        require(digest(ROOT/path)==value,path)
    for key in ("scripts","dependencies"):
        for path,value in lock[key].items():
            require(digest(ROOT/"tools"/path)==value,path)
    files = {f"repeat_{b}_{a}.csv" for b in METHODS for a in CFG}
    require(set(checks["files"])==files|{"history.txt","summary.csv","gaps.csv","mechanism.csv",
                                   "comparison.csv","leave_one.csv"},"artifacts")
    for p,h in checks["files"].items():
        require(digest(F/p)==h,p)
    require(not checks["failed"] and lock["appendix"]==digest(F/"history.txt"),"complete")
    for stage in ("candidate","reference"):
        rec = checks[stage]
        require(seal(rec)==checks[stage+"_sha256"] and rec["lock"]==seal(lock) and not rec["failed"],stage)
        for bank,attrs in METHODS.items():
            blocks = rec["done"][bank]
            binding = blocks["binding"]
            audit = checks["audits"][bank]
            require(len(set(blocks["blocks"]))==64 and binding["files"]==seal(lock["inputs"][bank])
                    and binding["lock"]==seal(lock) and binding["scripts"]==seal(lock["scripts"])
                    and binding["inputs"]==seal(audit["inputs"]) and set(binding["attrs"])==set(attrs)
                    and binding["units"]==[10,11,12,13] and not audit["inputs"]["failed"],"binding")
            require(binding["config"]==[[a,m,r] for a,(m,r) in CFG.items()] and
                    max(audit["budget_error"].values())<1e-14 and len(audit["endpoint"])==12 and max(audit["endpoint"])<=1e-11 and
                    audit["moment_error"]<1e-13,"endpoint")
            if stage=="reference":
                require(binding==dict(checks["candidate"]["done"][bank]["binding"],
                                      candidate=checks["candidate_sha256"]),"phase order")
    return checks["results"]["primary"]


def reconstruct(r):
    t,h,v = map(float,(r["t"],r["h"],r["k19"]))
    count,nonpos,kc,hc,hn = [int(r[k]) for k in ("floor_count","nonpos","k_floor","h_floor","h_nonpos")]
    require(max(abs(t),abs(h),abs(v))<=1 and 0<=nonpos<=count<=kc<=2000 and 0<=hn<=hc<=2000
            and all(0<=int(r[key])<=2000 for key in ("clip","k_clip","h_clip")),"range")
    f = count/2000
    scores = {"U":t,"C":(1-.1*f)*t,"Step":.99*t if count>=100 else t,"P99":.99*t,"K19":v}
    m2,m3,m4 = (float(r[k]) for k in ("m2","m3","m4"))
    small = dict(U=m2,C=m2-.2*m3+.01*m4,P99=float(r["P99"]),K19=float(r["K19"]))
    require(m3**2<=m2*m4+1e-15 and m4>=0 and all(math.isfinite(x) and x>=0 for x in small.values()),"moments")
    if count==0:
        require(scores["U"]==scores["C"]==scores["Step"] and m3==m4==0,"zero trigger")
    if kc==0:
        require(t==v and small["U"]==small["K19"],"cap")
    return scores,small,h,f


def effects(rows):
    ts,hs,fs = zip(*[(s["U"],h,f) for s,_,h,f in rows])
    err = [x-y for x,y in zip(ts,hs)]
    gs = [x*f for x,f in zip(ts,fs)]
    cf = [e-.1*g for e,g in zip(err,gs)]
    mean = avg(fs)
    # 排除本次重复，按其他 f 的均值及方差计算错配期望。
    sd2 = variance(fs)
    miss,fixed = [],[]
    for t,e,f in zip(ts,err,fs):
        mu = mean+(mean-f)/(N-1)
        var = (N*sd2-(f-mean)*(f-mu))/(N-1)
        miss.append((e-.1*mu*t)**2+(.1*t)**2*var)
        fixed.append((e-.1*mean*t)**2)
    order = sorted(fs)
    def quant(p):
        i = (N-1)*p
        return order[int(i)]+(i-int(i))*(order[int(i)+1]-order[int(i)])
    return dict(t_mean=avg(ts),c_error=avg(cf),step_rate=sum(f>=.05 for f in fs)/N,
                f_mean=mean,f_sd=math.sqrt(sd2),f05=quant(.05),f50=quant(.50),f95=quant(.95),
                e_mean=avg(err),g_mean=avg(gs),eg=avg([e*g for e,g in zip(err,gs)]),
                gg=avg([g*g for g in gs]),d_bias2=avg(cf)**2-avg(err)**2,d_var=variance(cf)-variance(err),
                real=avg([e*e for e in cf]),mismatch=avg(miss),fixed=avg(fixed))


def paired(x,y,ids,same):
    d = [avg([a-b for a,b in zip(xs,ys)]) for xs,ys in zip(x,y,strict=True)]
    x,y = list(map(avg,x)),list(map(avg,y))
    mu,base = avg(d),avg(y)
    se = math.sqrt(variance(d)/(len(d)-1))
    lo,hi = mu-3*se,mu+3*se
    label = "unchanged" if same else "harm" if lo>0 else "improve" if hi<0 else "insufficient"
    return dict(n=len(d),delta=mu,mcse=se,lower=lo,upper=hi,verdict=label,
                neg=sum(z<0 for z in d),pos=sum(z>0 for z in d),ties=d.count(0),
                reduction=100*(1-math.sqrt(avg(x)/base)) if base else "NA",
                min_d=min(d),max_d=max(d),min_b=ids[d.index(min(d))],max_b=ids[d.index(max(d))])


def read_bank(bank):
    shared,refs,records = {},{},{}
    for a,(m,r) in CFG.items():
        table = index(f"repeat_{bank}_{a}","attr unit b",24576)
        for attr in METHODS[bank]:
            for u in UNITS:
                cells = records[attr,u,a] = []
                for b in range(N):
                    row = table.pop((attr,u,str(b)))
                    require(row["bank"]==bank and row["config"]==a and
                            tuple(int(row[k]) for k in ("m","r","reads"))==(m,r,m*r),"design")
                    counts = [row[k] for k in ("floor_count","nonpos","k_floor","h_floor","h_nonpos")]
                    require(shared.setdefault((a,b),counts)==counts,"shared floors")
                    ref = [row[k] for k in ("h","h_floor","h_nonpos","h_clip")]
                    require(refs.setdefault((attr,u,b),ref)==ref,"shared H")
                    cells.append(reconstruct(row))
        require(not table,"extra row")
    return records


def gap_audit(bank,records,table):
    from itertools import combinations
    for arm in CFG:
        parts = {}
        for i,j in combinations(METHODS[bank],2):
            pair = i+"-"+j
            losses = parts[pair] = {k:[] for k in ("U","C","P99")}
            for b in range(N):
                x,y = [[records[a,u,arm][b] for u in UNITS] for a in (i,j)]
                require(all((p[0]["U"]>q[0]["U"])-(p[0]["U"]<q[0]["U"])==
                            (p[0]["C"]>q[0]["C"])-(p[0]["C"]<q[0]["C"]) for p in x for q in y),"sign")
                for key in losses:
                    # E[(X-Y)^2] 在乘积权重下等于两个方差加均值差平方。
                    left,right = [[s[key]-h for s,_,h,_ in group] for group in (x,y)]
                    losses[key].append(variance(left)+variance(right)+(avg(left)-avg(right))**2)
        parts["all"] = {k:[avg(w) for w in zip(*(a[k] for a in parts.values()))] for k in ("U","C","P99")}
        for pair,loss in parts.items():
            for key in ("U","P99"):
                l,r = loss["C"],loss[key]
                stats = paired(list(zip(l)),list(zip(r)),range(N),l==r)
                stats.update(rmse_left=math.sqrt(avg(l)),rmse_right=math.sqrt(avg(r)))
                compare(table.pop((bank,arm,pair,"C",key)),stats)


def main():
    primary = verify()
    summary = index("summary","bank attr unit config k score",1350)
    mechanism = index("mechanism","bank attr unit config",150)
    pairs = index("comparison","bank attr unit k left right",2490)
    leave = index("leave_one","kind omitted",68)
    gap_table = index("gaps","bank config pair left right",80)
    require(set(leave)=={("unit",u) for u in UNITS}|{("block",str(i)) for i in range(64)},"omissions")
    for bank,attrs in METHODS.items():
        records = read_bank(bank)
        gap_audit(bank,records,gap_table)
        for attr in attrs:
            data = {(u,a):records[attr,u,a] for u in UNITS for a in CFG}
            stats = {key:effects(row) for key,row in data.items()}
            for unit in (*UNITS,"all"):
                cols = UNITS if unit=="all" else (unit,)
                prefix = bank,attr,unit
                for a in CFG:
                    fx = {k:avg([stats[u,a][k] for u in cols]) for k in stats[cols[0],a]}
                    fx.update(eta_star=fx["eg"]/fx["gg"] if fx["gg"] else "NA",
                              linear=-.2*fx["eg"],quadratic=.01*fx["gg"],residual=0,
                              delta=fx["d_bias2"]+fx["d_var"],real_minus_mismatch=fx["real"]-fx["mismatch"],
                              real_minus_fixed=fx["real"]-fx["fixed"])
                    star = fx["eta_star"]
                    fx.update(rel_u=fx["e_mean"]/fx["t_mean"] if fx["t_mean"] else "NA",
                              rel_c=fx["c_error"]/fx["t_mean"] if fx["t_mean"] else "NA",
                              gain_fraction=1-(.1/star-1)**2 if star!="NA" and star>0 else "NA")
                    compare(mechanism.pop(prefix+(a,)),fx)
                for k in ("500","2000"):
                    loss,values = {},{}
                    contrasts = [("UA400","UA500"),("UA500","UB500"),("UA400","UB500")]
                    if k=="2000":
                        contrasts.append(("StepA400","UB500"))
                    for a in CFG:
                        if a!="A400":
                            contrasts.extend([("CA400","U"+a),("CA400","C"+a)])
                        for score in ("U","C","P99","K19","Step"):
                            if score=="Step" and k=="500":
                                continue
                            z = score+a
                            values[z] = [[s[score] for s,_,_,_ in data[u,a]] for u in cols]
                            err = [[s[score]-h for s,_,h,_ in data[u,a]] for u in cols]
                            if k=="500":
                                ls = [[r[score] for _,r,_,_ in data[u,a]] for u in cols]
                                bias,var = "NA","NA"
                            else:
                                ls = [[e*e for e in v] for v in err]
                                bias,var = avg([avg(v)**2 for v in err]),avg(list(map(variance,err)))
                            loss[z] = list(zip(*ls))
                            mse = avg(list(map(avg,ls)))
                            compare(summary.pop(prefix+(a,k,score)),dict(mse=mse,rmse=math.sqrt(mse),
                                                                   bias2=bias,var=var,n=N))
                            if score!="U":
                                contrasts.append((z,"U"+a))
                            if score not in ("U","C"):
                                contrasts.append(("C"+a,z))
                    for row in zip(*(loss[z] for z in ["CA400","UA400","UA500","UB500"])):
                        c,u,v,w = map(avg,row)
                        close(c-w,math.fsum([c-u,u-v,v-w]))
                    for x,y in contrasts:
                        same = (x,y)!=("CA400","UB500") and values[x]==values[y] and loss[x]==loss[y]
                        r = paired(loss[x],loss[y],range(N),same)
                        compare(pairs.pop(prefix+(k,x,y)),r)
                        if prefix+(k,x,y)!=("cifar10","P","all","2000","CA400","UB500"):
                            continue
                        compare(primary,r)
                        for (kind,number),record in leave.items():
                            ids = [j for j in range(N) if kind!="block" or j//32!=int(number)]
                            ix = [i for i,u in enumerate(UNITS) if kind!="unit" or u!=number]
                            def cut(name):
                                return [tuple(loss[name][j][i] for i in ix) for j in ids]
                            s = paired(cut(x),cut(y),ids,False)
                            sign = lambda v: (v>0)-(v<0)
                            s.update(sign_change=int(sign(r["delta"])!=sign(s["delta"])),
                                     decision_change=int(r["verdict"]!=s["verdict"]))
                            compare(record,s)
        del records
    require(not (summary or pairs or mechanism or gap_table),"extra rows")
    print(dict(checks=tests,max_abs=errors,primary=primary["verdict"],n=primary["n"]))


if __name__=="__main__":
    main()
