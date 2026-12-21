"""任务书附录 A、B 与 038 公开组件的附录 C 回算。"""
import csv,math,itertools
from pathlib import Path
import numpy as np

def v(m):
    return (m*m-3)/(m*(m-1)*(m-2))

def check_null():
    for m in range(3,9):
        x=np.arange(m)-(m-1)/2
        a=np.array(list(itertools.permutations(range(m))),dtype=float)
        n=(a@x)/(x@x)
        i,j=np.triu_indices(m,k=1)
        k=np.sign(a[:,j]-a[:,i]).mean(1)
        s=((m+1)*n-3*k)/(m-2)
        assert abs(s.mean())<1e-12 and abs(s.var()-v(m))<1e-12
        assert abs((n*k).mean()-2*(m+1)/(3*m*(m-1)))<1e-12

def forecasts():
    root=Path("reports/038")
    with (root/"components.csv").open() as f:
        D={(t["bank"],t["attr"],t["config"]):t for t in csv.DictReader(f)}
    with (root/"replica.csv").open() as f:
        for a in csv.DictReader(f):
            bank,attr,m,s=a["bank"],a["attr"],int(a["m"]),a["score"]
            if a["unit"]!="all" or s not in ("Orig","Ratio"): continue
            col="F" if s=="Orig" else "mult_Ratio"
            f2,f3=[float(D[bank,attr,f"{m}x{r}"][col]) for r in (2,3)]
            d=float(a["delta"])
            slope=v(m)*(f3*f3-f2*f2)
            inv=1/2000-d/slope if slope!=0 else -1
            star=1/inv if 1/2000<=inv<=1 else None
            y=[d+(1/k-1/2000)*slope for k in (64,128,192,256,384,512,1024,2000)]
            yield bank,attr,m,s,d,slope,star,y

if __name__=="__main__":
    check_null()
    for b,a,m,s,d,h,k,y in forecasts():
        print(b,a,m,s,round(h,9),None if k is None else round(k,2),
              *[f"{z*1e6:+.3f}" for z in y])

def replay_history():
    from pathlib import Path
    from collections import defaultdict
    from model037 import coefficients
    q=Path("reports")
    zs=defaultdict(list)
    with (q/"037/gains.csv").open() as f:
        for v in csv.DictReader(f):
            zs[v["bank"],int(v["m"]),int(v["r"])].append(float(v["chat"]))
    a=defaultdict(dict)
    with (q/"038/repeat.csv").open() as f:
        for v in csv.DictReader(f):
            key=v["bank"],v["attr"],int(v["m"]),int(v["r"])
            j=int(v["b"]),int(v["unit"])
            assert j not in a[key]
            a[key][j]=[float(v[k]) for k in ("Orig","Ratio","H","theta","theta_H")]
    inv=lambda x:2*np.sin(np.pi*x/6)
    for bank,attr,m in sorted({key[:3] for key in a}):
        w=[];moves=[];sc=[]
        for r in (2,3):
            d=a[bank,attr,m,r]
            assert len(d)==1024
            o,t,h,u,g=np.array([d[j] for j in sorted(d)]).T
            x=u-g
            e=inv(o)-inv(h)
            z=e-x
            w.append(np.array([x*x,2*x*z,z*z,(o-h)**2-e*e,(o-h)**2]).mean(1))
            moves.append([o.mean(),t.mean(),inv(o).mean()])
            c=np.mean(zs[bank,m,r])
            sc.append(coefficients(m,r,0)[0]/coefficients(m,r,c)[0])
        diff=(w[1]-w[0])*1e6
        assert abs(sum(diff[:4])-diff[4])<1e-9
        print(bank,attr,m,np.round(diff,4),
              np.round(100*(np.array(moves[1])/moves[0]-1),4),
              round(100*(sc[0]/sc[1]-1),4))

    from score039 import panel39
    with (q/"038/repeat.csv").open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==16384
    for m in (32,64):
        for r in (2,3):
            data=[row for row in rows if row["config"]==f"{m}x{r}"]
            assert len(data)==4096
            means=np.array([[float(row[k]) for k in ("s","p","theta","chat")] for row in data])
            means[:,3]*=(m-1)/(m-3)
            for key,col in panel39(m,r,means).items():
                err=abs(col-np.array([float(row[key]) for row in data])).max()
                assert err<=(1e-9 if key=="Ratio" else 1e-11)
                print(m,r,key,float(err))


if __name__=="__main__":
    replay_history()
