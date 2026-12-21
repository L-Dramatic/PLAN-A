"""034 仅依赖标准库。核验公开表及判据，不访问本地实验缓存。"""
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
F = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"reports/034"
N = 2048
UNITS = ("6","7","8","9")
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
    require(seal(lock)==checks["lock_sha256"]=="f869cdd2517445cf87b21ce4816e0c1676bd07c52e29624162306ef9bcdb67f8","lock")
    require(lock["tests"]==seal(checks["tests"]) and checks["tests"]["scripts"]==lock["scripts"],"tests")
    task = ROOT/"reports/034/TASK.md"
    require(lock["task"]==digest(task if task.is_file() else ROOT/"CODEX_NEXT.md"),"task")
    for path,value in lock["history"].items():
        require(digest(ROOT/path)==value,path)
    for key in ("scripts","dependencies"):
        for path,value in lock[key].items():
            require(digest(ROOT/"tools"/path)==value,path)
    require(set(checks["files"])=={"history.txt","summary.csv","repeat.csv","mechanism.csv",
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
                    and binding["units"]==[6,7,8,9] and not audit["inputs"]["failed"],"binding")
            require(len(audit["endpoint"])==6 and max(audit["endpoint"])<=1e-11 and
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
    # 离开一道重复，按其他 f 的均值及方差计算错配期望。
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
    return dict(f_mean=mean,f_sd=math.sqrt(sd2),f05=quant(.05),f50=quant(.50),f95=quant(.95),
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


def main():
    primary = verify()
    repeat = index("repeat","bank attr config unit b",98304)
    summary = index("summary","bank attr unit config k score",540)
    mechanism = index("mechanism","bank attr unit config",60)
    pairs = index("comparison","bank attr unit k left right",900)
    leave = index("leave_one","kind omitted",68)
    shared = {}
    for bank,attrs in METHODS.items():
        for attr in attrs:
            data,stats = {},{}
            for u in UNITS:
                for a in "AB":
                    rows = []
                    for b in range(N):
                        row = repeat[bank,attr,a,u,str(b)]
                        counts = [row[k] for k in ("floor_count","nonpos","k_floor","h_floor","h_nonpos")]
                        require(shared.setdefault((bank,a,b),counts)==counts,"shared floors")
                        if a=="B":
                            other = repeat[bank,attr,"A",u,str(b)]
                            require(all(row[x]==other[x] for x in ("h","h_floor","h_nonpos","h_clip")),"H")
                        rows.append(reconstruct(row))
                    data[u,a] = rows
                    stats[u,a] = effects(rows)
            for unit in (*UNITS,"all"):
                cols = UNITS if unit=="all" else (unit,)
                prefix = bank,attr,unit
                for a in "AB":
                    fx = {k:avg([stats[u,a][k] for u in cols]) for k in stats[cols[0],a]}
                    # 与公开表一致，all 的分位数在 b × 单元上插值。重复的 f 仍只对应 N 次抽样。
                    flat = sorted(z[3] for u in cols for z in data[u,a])
                    for key,p in (("f05",.05),("f50",.5),("f95",.95)):
                        pos = p*(len(flat)-1)
                        ix = int(pos)
                        fx[key] = flat[ix]+(pos-ix)*(flat[ix+1]-flat[ix])
                    fx.update(eta_star=fx["eg"]/fx["gg"] if fx["gg"] else "NA",
                              linear=-.2*fx["eg"],quadratic=.01*fx["gg"],residual=0,
                              delta=fx["d_bias2"]+fx["d_var"],real_minus_mismatch=fx["real"]-fx["mismatch"],
                              real_minus_fixed=fx["real"]-fx["fixed"])
                    compare(mechanism[prefix+(a,)],fx)
                for k in ("500","2000"):
                    loss,values = {},{}
                    contrasts = [("UA","UB"),("CA","UB"),("CA","CB")]
                    for a in "AB":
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
                            compare(summary[prefix+(a,k,score)],dict(mse=mse,rmse=math.sqrt(mse),
                                                                   bias2=bias,var=var,n=N))
                            if score!="U":
                                contrasts.append((z,"U"+a))
                            if score not in ("U","C"):
                                contrasts.append(("C"+a,z))
                    for x,y in contrasts:
                        same = values[x]==values[y] and loss[x]==loss[y]
                        r = paired(loss[x],loss[y],range(N),same)
                        compare(pairs[prefix+(k,x,y)],r)
                        if prefix+(k,x,y)!=("cifar10","P","all","2000","CA","UA"):
                            continue
                        compare(primary,r)
                        for (kind,number),record in leave.items():
                            ids = [j for j in range(N) if kind!="block" or j//32!=int(number)]
                            ix = [i for i,u in enumerate(UNITS) if kind!="unit" or u!=number]
                            def cut(name):
                                return [tuple(loss[name][j][i] for i in ix) for j in ids]
                            same = all(values[x][i][j]==values[y][i][j] for i in ix for j in ids)
                            s = paired(cut(x),cut(y),ids,same)
                            sign = lambda v: (v>0)-(v<0)
                            s.update(sign_change=int(sign(r["delta"])!=sign(s["delta"])),
                                     decision_change=int(r["verdict"]!=s["verdict"]))
                            compare(record,s)
    print(dict(checks=tests,max_abs=errors,primary=primary["verdict"],n=primary["n"]))


if __name__=="__main__":
    main()
