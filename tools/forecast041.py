import csv
from collections import defaultdict
from statistics import fmean
from pathlib import Path

F=Path('reports/040')
K=(64,128,160,192,224,256,384,512,1024,2000)
HIST=(64,128,192,256,384,512,1024,2000)
def read(name):
    with (F/(name+'.csv')).open(encoding='utf8',newline='') as f:
        yield from csv.DictReader(f)

def forecast():
    c=defaultdict(list)
    l={}
    for row in read('coefficients'):
        if row['H']!='Hout': continue
        assert not int(row['invalid'])
        a=(row['bank'],row['attr'])
        for var in ['D','As','Ax','Ac']:
            c[a,int(row['m']),var].append(float(row[var]))
    assert len(c)==32 and all(len(v)==1024 for v in c.values())
    for row in read('summary'):
        if row['H']!='Hout': continue
        a=(row['bank'],row['attr'])
        key=a,int(row['m']),int(row['k'])
        for pos in ('left','right'):
            ij=(*key,row[pos])
            assert ij not in l
            l[ij]=float(row['rmse_'+pos])**2
    assert len(l)==512
    for a in sorted({t[0] for t in c}):
        def estimate(w,terms):
            d,s=[sum(wt*sum(fmean(c[a,m,v]) for v in vars_) for wt,m in
                    [(w,32),(1-w,64)]) for vars_ in [('D',),terms]]
            return d,s
        def risk(m,k,label):
            def r(t): return l[a,m,t,label]
            if k in HIST: return r(k)
            i=max(t for t in HIST if t<k)
            j=min(t for t in HIST if t>k)
            return r(j)+(r(i)-r(j))*(1/k-1/j)/(1/i-1/j)
        dm,am=estimate(1/3,('As','Ax'))
        inv=1/2000-dm/am if am!=0 else -1
        root=1/inv if 1/2000<inv<1/64 else None
        for k in K:
            t=1/k-1/2000
            scores={}
            for name,w,terms in [('main',1/3,('As','Ax')),('constant',1/3,()),
                           ('simple',1/3,('As',)),('linear_m',.5,('As','Ax')),
                           ('curve',1/3,('As','Ax','Ac'))]:
                d,s=estimate(w,terms)
                scores[name]=d+t*s
            for rule in ['Orig','Ratio','Plug','P99']:
                l0=risk(32,k,rule+'2')
                la=(l0+2*risk(64,k,rule+'2'))/3
                lb=risk(32,k,rule+'3')
                scores[rule+'_A0']=la-l0
                scores[rule+'_B0']=lb-l0
                scores[rule+'_BA']=lb-la
                scores[rule+'_direct']=(lb-l0+2*(risk(64,k,rule+'3')-risk(64,k,rule+'2')))/3
            yield dict(bank=a[0],attr=a[1],k=k,D=dm,A=am,root=root,**scores)

if __name__=='__main__':
    rows=list(forecast())
    assert len(rows)==40
    for r in rows:
        if r['k']==64:
            print(r['bank'],r['attr'],'root',None if r['root'] is None else round(r['root'],2))
        if r['bank']=='cifar10' and r['attr']=='P':
            print(r['k'],*(f'{1e6*r[s]:+.3f}' for s in ('Orig_A0','Orig_B0','Orig_BA','main')))
