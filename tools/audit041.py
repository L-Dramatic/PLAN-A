"""端点独立切片、作者实现、直接矩与标量积分。"""
import math
import numpy as np
from scipy.stats import rankdata
from audit038 import direct
from model038 import bridge
from freeze041 import J,Ks,Q

def audit(x,ma,z,moments,xr,yr,sp,tau,pq,tq,g,reference,ids):
    from _rmse_corrected import _estimate,_spearman_kendall
    from corrected_lds import corrected_pearson
    r,m,q=ma.shape
    errors=dict(author=0.,ordinary=0.,integral=0.,prefix=0.)
    def near(a,b,kind="ordinary"):
        if isinstance(a,str) or isinstance(b,str):
            assert a==b
            return
        err=float(np.max(np.abs(np.subtract(a,b))))
        assert err<=(1e-9 if kind=="integral" else 1e-11),(kind,err)
        errors[kind]=max(errors[kind],err)

    y=sum(ma[i] for i in range(r))/r
    assert np.array_equal(z,y)
    for arr,fast in ((x,xr),(y,yr)):
        ranks=rankdata(arr,axis=0,method="average")
        assert np.array_equal(fast[1].T,2*ranks)
        pairs=np.array([np.sum(v*(v-1)//2) for v in
                        (np.unique(col,return_counts=True)[1] for col in arr.T)])
        assert np.array_equal(pairs,fast[2])
    direct_sp,direct_k=_spearman_kendall(x,y)
    near(sp,direct_sp)
    assert np.array_equal(tau,direct_k)
    a=x.T.copy()
    b=y.T.copy()
    a-=a.mean(1,keepdims=True)
    b-=b.mean(1,keepdims=True)
    A=(a*a).sum(1)/(m-1)
    V=(b*b).sum(1)/(m-1)
    # Independent explicit row loop, preserving the physical order under cancellation.
    mx,my=sum(x)/m,sum(y)/m
    C=sum((i-mx)*(j-my) for i,j in zip(x,y))/(m-1)
    S=sum(((ma[j]-y)**2).sum(0) for j in range(r))/(m*(r-1))
    for name,l,u in zip(("A","V","S","cov"),moments,(A,V,S,C)):
        delta=abs(l-u)
        scale=np.maximum(abs(l),abs(u))
        assert (delta<=1e-11+1e-12*scale).all(),name
        errors[name+"_abs"]=float(delta.max())
        errors[name+"_rel"]=float(np.divide(delta,scale,out=np.zeros_like(delta),where=scale>0).max())
    raw=V-S/r
    p=C/np.sqrt(A*V)
    theta=C/np.sqrt(A*np.maximum(raw,V/4))
    near(pq,p)
    near(tq,theta.clip(-1,1))
    author_q,diag=corrected_pearson(x,y,ma.var(0,ddof=1).mean(0)/r,clip=2.)
    near(tq,author_q)
    v0,s0=moments[1:3]
    assert np.array_equal(diag["floored"],raw<V/4)
    for test in (lambda v,s:v-s/r==v/4,lambda v,s:v-s/r<=0,lambda v,s:abs(v-s/r)<1e-12):
        assert np.array_equal(test(V,S),test(v0,s0))
    assert np.array_equal(abs(theta)>1,abs(pq*np.sqrt(v0/np.maximum(v0-s0/r,v0/4)))>1)

    cols=[((m+1)*direct_sp-3*direct_k)/(m-2),p,theta.clip(-1,1),S/(r*V)]
    for k,j in [(Q,0),(64,0),(256,0),(128,13),(160,7),(192,27),(224,43),(384,48),(512,33),(1024,63)]:
        a=np.arange(q) if k==Q else ids[j,:k]
        i=-1 if k==Q else Ks.index(k)*J+j
        if j==0:
            auth=_estimate("corrected",np.take(x,a,axis=1),np.take(ma,a,axis=2))
            near(auth,g["Orig"][i],"author")
        t,pbar,th,w=[math.fsum(v[a])/k for v in cols]
        for key,value in zip(("s","p","theta","W"),(t,pbar,th,w)):
            near(value,g[key][i],"prefix")
        small=abs(pbar)<=1e-12
        f=1. if small else th/pbar
        mult=dict(Orig=f)
        flags=dict(small=small,rank_clip=abs(t)>1)
        if not reference:
            c=(m-3)/(m-1)*w
            bad=not 0<=c<1
            flags.update(bad=bad,fallback=bad or small)
            mult.update(Ratio=f,Plug=f)
            if not flags["fallback"]:
                mult.update(Ratio=f*direct(m,r,0.)[0]/direct(m,r,c)[0],Plug=1/math.sqrt(1-c))
            near(.99*bridge(t,f),g["P99"][i])
            near((bridge(t,mult["Ratio"])+bridge(t,mult["Plug"]))/2,g["Half"][i],"integral")
        for key,vv in mult.items():
            near(bridge(t,vv),g[key][i],"integral" if key=="Ratio" else "ordinary")
            flags["bridge_"+key]=abs(2*math.sin(math.pi*max(-1,min(1,t))/6)*vv)>1
        for key,arr in dict(floor=raw<V/4,equal=raw==V/4,clip=abs(theta)>1,
                            x_ties=xr[2],y_ties=yr[2],x_tied=xr[2]>0,y_tied=yr[2]>0).items():
            flags[key]=arr[a].sum()
        for key,val in flags.items():
            assert g[key][i]==val,key
    return errors
