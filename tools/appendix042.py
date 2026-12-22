"""Public secondary check. Run from repository root with python -I -S -B."""
import csv,math,sys
from pathlib import Path
from statistics import fmean as avg,stdev,pvariance

# (m,r) -> (rmse, signed bias, sd with ddof=1)
OLD={
 (50,2):(.008730830597520348,.0008984874540897325,.008706268937466746),
 (50,3):(.010137257340883958,.006530551645994091,.007772899809695699),
 (200,2):(.004504425414982989,.002394039957472462,.003825124690209218),
 (200,3):(.003950084727667165,.002042404945666231,.0033895718580036547)}
def read(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)
def sub(x,y):
    return [a-b for a,b in zip(x,y,strict=True)]
def ci(d):
    v=avg(d)
    t=3*stdev(d)/math.sqrt(len(d))
    return v,v-t,v+t
def direction(s,t):
    if s[2]<0 and t[1]>0:return 'confirm'
    if s[1]>0 or t[2]<0:return 'refute'
    return 'insufficient'
def forecast():
    h={}
    for z in read('reports/041/summary.csv'):
        if (z['bank'],z['attr'],z['left'],z['right'])==('cifar10','E','COrig','AOrig'):
            k=int(z['k'])
            assert k not in h
            h[k]=float(z['delta'])
    out={}
    for m in (50,200):
        for r in (2,3):
            v,a,s=OLD[m,r]
            assert abs(v*v-a*a-s*s*199/200)<1e-15
        d=OLD[m,3][0]**2-OLD[m,2][0]**2
        out[m,2000]=d
        out[m,64]=d+(48/m)*(h[64]-h[2000])
    return out
def audit(path):
    l,e,ref,seen={},{},{},set()
    for row in read(path):
        b,m,r,k,j=[int(row[t]) for t in ('b','m','r','k','groups')]
        assert 0<=b<512 and m in (50,200) and r in (2,3) and k in (64,2000)
        assert j==(64 if k==64 else 1)
        key=b,m,r,k
        assert key not in seen
        seen.add(key)
        h=float(row['H'])
        assert math.isfinite(h) and abs(h)<=1+1e-12
        assert ref.setdefault((b,k),h)==h
        for a in ('Orig','Plug'):
            ix=(m,r,k,a)
            v,w,s=map(float,(row['loss_'+a],row['err_'+a],row[a]))
            assert all(map(math.isfinite,(v,w,s))) and abs(w-s+h)<1e-11
            assert 0<=v<=4+1e-11 and v+1e-11>=w*w
            if j==1:assert abs(v-w*w)<1e-11
            l.setdefault(ix,[None]*512)[b]=v
            e.setdefault(ix,[None]*512)[b]=w
    assert len(seen)==4096 and len(ref)==1024
    primary={}
    for m in (50,200):
        for k in (64,2000):
            gaps={}
            for a in ('Orig','Plug'):
                x,y=[l[m,r,k,a] for r in (2,3)]
                gaps[a]=d=sub(y,x)
                print(m,k,a,'RMSE2/3',math.sqrt(avg(x)),math.sqrt(avg(y)),'delta,lo,hi',ci(d))
                if k==2000:
                    u,v=[e[m,r,k,a] for r in (2,3)]
                    v1=avg(v)**2-avg(u)**2
                    v2=pvariance(v)-pvariance(u)
                    assert abs(v1+v2-avg(d))<1e-11
                    print('mean_error_squared,variance',v1,v2)
                if m==50 and a=='Orig':primary[k]=ci(d)
            print('Orig gap minus Plug gap',ci(sub(gaps['Orig'],gaps['Plug'])))
            for r in (2,3):
                print('Plug minus Orig',r,ci(sub(l[m,r,k,'Plug'],l[m,r,k,'Orig'])))
    print('numeric verdict subject to protocol checks',direction(primary[64],primary[2000]))
if __name__=='__main__':
    for key,v in forecast().items():print('prediction',key,v)
    if len(sys.argv)>1:audit(sys.argv[1])
