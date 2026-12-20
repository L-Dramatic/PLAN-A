"""025 分块汇总。偏差主判与实际平方误差筛查分开。"""
import math

import numpy as np

from sim025 import BLOCKS, METHODS, N, PAIRS, QS, require

BASE = ("zero","a","d","p")


def mean_se(v):
    if np.all(v==v[0]):
        return float(v[0]),0.
    return float(np.mean(v)),float(np.std(v,ddof=1)/math.sqrt(len(v)))


def judge(margins,se):
    if not margins or se is None or not all(math.isfinite(x) for x in [*margins,se]):
        return "incomplete"
    if min(margins)>3*se:
        return "retain"
    if min(margins)<-3*se:
        return "stop"
    return "unresolved"


def overall(status):
    if len(status)!=4 or "incomplete" in status:
        return "incomplete"
    if "stop" in status:
        return "stop"
    return "retain" if all(x=="retain" for x in status) else "unresolved"


def estimate(pred,e):
    b,se = mean_se(e)
    row = dict(bias=b,se=se,three_se=3*se)
    margins = []
    for k in BASE:
        c = pred.get(k,0.)
        row["error_"+k] = b-c
        row["abs_"+k] = abs(b-c)
        if k!="p":
            p = pred["p"]
            margin = (int(p>c)-int(p<c))*(b-(p+c)/2)
            row["margin_"+k] = margin
            margins.append(margin)
    row["min_margin"] = min(margins)
    row["status"] = judge(margins,se) if pred["main"] else "diagnostic"
    return row


def tables(predictions,rows):
    require(len(predictions)==36 and len(rows)==36*BLOCKS,"missing block")
    cells = {}
    for z in rows:
        key = tuple(z[k] for k in ("i","j","m","r"))
        by_b = cells.setdefault(key,{})
        require(z["b"] not in by_b and z["n"]==N and all(math.isfinite(x) for x in z.values()),"block")
        by_b[z["b"]] = z
    require(len(cells)==36,"grid")
    summary,leaves,methods,comparison,differences = [],[],[],[],[]
    decisions = [[] for _ in range(BLOCKS)]
    tests = []
    for pred in predictions:
        keys = {k:pred[k] for k in ("i","j","m","r")}
        i,j,m,r = keys.values()
        cell = cells[i,j,m,r]
        require(set(cell)==set(range(BLOCKS)),"missing key")
        def col(k):
            return np.asarray([cell[b][k] for b in range(BLOCKS)],float)
        e,cv,raw = map(col,("e","lcv","naive"))
        require(np.max(abs(e+cv-raw))<=1e-12,"cv")
        est = estimate(pred,e)
        naive,raw_se = mean_se(raw)
        lcv,cv_se = mean_se(cv)
        summary.append(dict(**pred,**est,naive=naive,naive_se=raw_se,lcv=lcv,lcv_se=cv_se,
                            lcv_z=lcv/cv_se if cv_se else None,blocks=BLOCKS,n=N*BLOCKS,
                            floor=int(col("floor").sum()),nonpositive=int(col("nonpositive").sum()),
                            clip=int(col("T_clip").sum())))
        for b in range(BLOCKS):
            rec = estimate(pred,np.delete(e,b))
            leaves.append(dict(**keys,omit_b=b,**rec))
            if pred["main"]:
                decisions[b].append(rec["status"])
        if r==5:
            diff,dse = mean_se(e-np.array([cells[i,j,m,20][b]["e"] for b in range(BLOCKS)]))
            differences.append(dict(i=i,j=j,m=m,observed=diff,se=dse,predicted=pred["d_diff"],
                                    error=diff-pred["d_diff"],absolute=abs(diff-pred["d_diff"])))
        for q in QS:
            mse = {k:col(k+"_mse"+str(q)) for k in (METHODS if r==5 else ("T",))}
            ref = math.sqrt(mse["T"].mean())
            for k,x in mse.items():
                bias,bse = mean_se(col(k+"_bias"))
                loss,lse = mean_se(x)
                rmse = math.sqrt(loss)
                methods.append(dict(**keys,Q=q,method=k,n=N*BLOCKS//q,bias=bias,abs_bias=abs(bias),
                    bias_se=bse,sd=math.sqrt(max(0.,loss-bias*bias)),mse=loss,mse_se=lse,rmse=rmse,
                    rmse_change_pct=100*(rmse/ref-1),floor=int(col("floor").sum()),
                    clip=int(col(k+"_clip").sum())))
            if r!=5:
                continue
            for a,c in PAIRS:
                label = a+"_vs_"+c+"_"+str(q)
                better,worse = (int(col(label+"_"+k).sum()) for k in ("better","worse"))
                delta = mse[a]-mse[c]
                d,se = mean_se(delta)
                check = None
                if pred["main"] and q==2000 and a=="T_J":
                    if c=="T":
                        check = int(d<0)
                    if j==2 and c in ("T_beta","T_F"):
                        check = int(d < -3*se)
                    if check is not None:
                        tests.append(check)
                comparison.append(dict(**keys,Q=q,left=a,right=c,diff=d,se=se,three_se=3*se,
                    better=better,worse=worse,tied=N*BLOCKS//q-better-worse,
                    blocks_lower=int((delta<0).sum()),blocks_higher=int((delta>0).sum()),passed=check))
    for row in leaves:
        row["overall"] = overall(decisions[row["omit_b"]])
    require(len(tests)==8,"screen")
    gate = dict(primary=overall([x["status"] for x in summary if x["main"]]),
                screen="candidate" if all(tests) else "not_selected",passed=sum(tests),
                leave=[overall(s) for s in decisions])
    return gate,dict(predictions=predictions,blocks=rows,summary=summary,leave_one=leaves,
                     methods=methods,comparison=comparison,differences=differences)
