"""040 任务书附录 A、B、C，保留原始核验。"""
import csv
from pathlib import Path
import numpy as np

def replay():
    p=Path('reports/039')
    ks=[64,128,192,256,384,512,1024,2000]
    tab=np.full((4,8,2,2,512,2),np.nan)
    with (p/'repeat_cifar10_P.csv').open(encoding='utf8',newline='') as f:
        for x in csv.DictReader(f):
            if x['m']!='64': continue
            key=(ks.index(int(x['k'])),int(x['r'])-2,int(x['unit'])-24,int(x['b']))
            assert np.isnan(tab[(0,)+key]).all()
            for i,s in enumerate(('Orig','Ratio','Plug','P99')):
                tab[(i,)+key]=float(x['err_'+s]),float(x['loss_'+s])
    assert np.isfinite(tab).all()
    avg,loss=tab[...,0],tab[...,1]
    def d(x):
        return (x[:,:,1]-x[:,:,0]).mean(2)
    m=d(loss)
    v=d(loss-avg**2)*64/63
    v[:,-1]=0
    z=m-v
    t=m[0]
    print('flip',sum((t[0]<0)&(t[-1]>0)),sum((t[0]>0)&(t[-1]<0)))
    for i,k in enumerate(ks):
        shift=t[i].mean()/(2*d(avg)[0,i].mean())
        print(k, *(f'{x*1e6:.4f}' for x in (t[i].mean(),v[0,i].mean(),
            z[0,i].mean(),z[1,i].mean())),f'{shift:.7f}')
    with (p/'comparison.csv').open(encoding='utf8',newline='') as f:
        rows=[x for x in csv.DictReader(f) if x['right']=='Plug' and
              x['left_r']==x['right_r'] and x['unit']=='all' and x['score']=='Ratio']
    print('vs Plug',*[sum(x['verdict']==s for x in rows)
                        for s in ('improve','harm','uncertain')])
if __name__=='__main__':
    replay()

from hashlib import sha256
import numpy as np

def plan40(R,M):
    dig=[sha256() for _ in range(3)]
    totals=np.zeros(2,dtype=np.int64)
    for b in range(512):
        mask=np.random.default_rng([39,R,b,0]).permutation(M)
        src=np.tile(np.arange(R,dtype=np.int64),(M,1))
        ix=np.random.default_rng([39,R,b,1]).permuted(src,axis=1)
        q=np.tile(np.arange(2000,dtype=np.int64),(64,1))
        ids=np.random.default_rng([39,R,b,2]).permuted(q,axis=1)
        out=np.sort(mask[64:])
        rnd=np.sort(np.random.default_rng([40,R,b,0]).permutation(M)[64:])
        assert len(out)==len(rnd)==M-64 and not np.isin(mask[:64],out).any()
        totals+=[np.isin(mask[:m],rnd).sum() for m in (32,64)]
        dig[0].update(np.r_[b,mask,ix[:,:5].ravel()].astype('<i8').tobytes())
        dig[1].update(ids.astype('<i4').tobytes())
        dig[2].update(np.r_[b,out,rnd].astype('<i8').tobytes())
    return [h.hexdigest() for h in dig],totals.tolist()

if __name__=='__main__':
    for R,M in [(40,300),(20,400)]:
        hashes,totals=plan40(R,M)
        print(R,M,*totals)
        print(*hashes,sep='\n')

import itertools
import numpy as np

def curve(z):                          # Q x 3, columns s,p,theta
    n=len(z)
    s,p,t=z.mean(axis=0)
    if n<2 or not np.isfinite(z).all() or abs(s)>=1 or abs(p)<=1e-12:
        raise ValueError("boundary")
    ds,dp,dt=(z-z.mean(axis=0)).T
    c=np.pi/6
    a=np.sin(c*s)
    a1=c*np.cos(c*s)*ds
    a2=-c*c*a*ds**2
    w=t/p
    w1=(dt-w*dp)/p
    w2=-2*dp*w1/p
    x=a*w
    if abs(x)>=.5:
        raise ValueError("clip")
    x1=a1*w+a*w1
    x2=a2*w+2*a1*w1+a*w2
    v=1-x*x
    g=x1/(c*np.sqrt(v))
    h=(x2+x*x1**2/v)/(c*np.sqrt(v))
    return np.arcsin(x)/c,g,h

def predict(z2,z3,zh):
    h,gh,hh=curve(zh)
    def single(z):
        f,g,w=curve(z)
        return np.array([(f-h)**2, g@g, -2*(g@gh), gh@gh, (f-h)*(w-hh).sum()])
    out=single(z3)-single(z2)
    out[1:]/=(len(zh)-1)
    return out    # D, score variance, cross covariance, H variance (0), curvature

def test():
    rng=np.random.default_rng(40)
    z2,z3,zh=rng.normal([.18,.19,.25],[.05,.03,.05],(3,9,3))
    s,p,t=z2.mean(0)
    f,g,h=curve(z2)
    def score(z):
        s,p,t=z
        return 6/np.pi*np.arcsin(np.sin(np.pi*s/6)*t/p)
    x=z2.mean(0)
    eps=.001
    for i,d in enumerate(z2-x):
        l,r=score(x-eps*d),score(x+eps*d)
        assert abs((r-l)/(2*eps)-g[i])<1e-7
        assert abs((l+r-2*f)/eps**2-h[i])<1e-7
    y=predict(z2,z3,zh)
    assert y[3]==0
    h0,gh,hh=curve(zh)
    ids=list(itertools.combinations(range(9),3))
    def linear(z):
        f,g,_=curve(z)
        return np.mean((f-h0+(g-gh)[np.asarray(ids)].mean(1))**2)
    assert abs(linear(z3)-linear(z2)-y[0]-(1/3-1/9)*sum(y[1:4]))<1e-13
    def exact(z,scale):
        x=z.mean(0)
        return np.array([score(x+scale*(z[list(j)].mean(0)-x)) for j in ids])
    def diff(t):
        base=exact(zh,t)
        return np.mean((exact(z3,t)-base)**2-(exact(z2,t)-base)**2)
    assert abs((diff(eps)+diff(-eps)-2*y[0])/(2*eps**2)-(1/3-1/9)*sum(y[1:]))<1e-7
    print("directional derivatives, linear sampling and curvature OK")

if __name__=='__main__':
    test()
