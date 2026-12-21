import csv
from pathlib import Path
import numpy as np
F=Path("reports")
def rows(name):
    with (F/name).open(encoding='utf8',newline='') as f:
        yield from csv.DictReader(f)

def replay():
    klist=[64,128,192,256,384,512,1024,2000]
    orig=np.full((3,8,2,512),np.nan)
    rp=np.full((3,8,2,512),np.nan)
    key=lambda x:(x['unit'],x['b'],x['k'],x['r'])
    old={key(x):x for x in rows('039/repeat_cifar10_P.csv') if x['m']=='64'}
    assert len(old)==16384
    for x in rows('040/moment_cifar10_P.csv'):
        if x['m']!='64': continue
        b,u,k=int(x['b']),int(x['unit'])-24,klist.index(int(x['k']))
        def loss(s,r,h):
            y=old[x['unit'],x['b'],x['k'],str(r)]
            l=float(y['loss_'+s])
            if h:
                l+=float(x[h+'2'])-2*float(x[h+'_'+s+str(r)])
            return l
        for i,h in enumerate(('', 'rand','out')):
            orig[i,k,u,b]=loss('Orig',3,h)-loss('Orig',2,h)
        rp[:,k,u,b]=loss('Ratio',3,'out'),loss('Plug',3,'out'),float(x['g2_ratio_plug'])
    assert np.isfinite(orig).all() and np.isfinite(rp).all()
    flip=(orig[:,0].mean(1)<0)&(orig[:,-1].mean(1)>0)
    print("flip",*flip.sum(1),flip.all(0).sum(),(flip[0]&flip[2]).sum())
    R,P,G=rp.mean((2,3))*1e6
    d=R-P
    def L(w): return (P+w*d-w*(1-w)*G).mean()
    w0=np.clip(.5-d.mean()/(2*G.mean()),0,1)
    w=np.clip(.5-d/(2*G),0,1)
    hard=L((d<0).astype(float))
    print("MSE",*[f"{v:.5f}" for v in [P.mean(),R.mean(),hard,L(.5),L(w0),L(w)]])
    print("weight",f"{w0:.6f}","gain_pct",f"{100*(1-np.sqrt(L(w)/L(w0))):.5f}")
    z={}
    for x in rows('040/comparison.csv'):
        if not x['right'].startswith('Plug'):continue
        key0=x['H'],x['bank'],x['attr'],x['m'],x['left']
        z.setdefault(key0,{})[int(x['k'])]=float(x['delta'])
    assert len(z)==48
    for h in ('H0','Hrand','Hout'):
        t=[v for x,v in z.items() if x[0]==h and x[2]=='P']
        a=[v for x,v in z.items() if x[0]==h and x[2]!='P']
        print(h,len(t),sum(v[64]>0>v[2000] for v in t),len(a),sum(min(v.values())>0 for v in a))
if __name__=='__main__':
    replay()
