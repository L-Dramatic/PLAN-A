"""Explore within-training-class score shifts on a fixed retraining panel."""
import argparse
from pathlib import Path
import numpy as np
from diagnose_lds import load
from swap import pair_stats,standardized,sums,mean,write_rows,pair_indices

def centered(a,tl):
    b=a.astype(float,copy=True)
    for c in np.unique(tl):
        pool=tl==c
        b[pool]-=b[pool].mean(axis=0,keepdims=True)
    return b

def top(a,tl,ql,k):
    res=[]
    for i,label in enumerate(ql):
        pool=np.flatnonzero(tl==label)
        if len(pool)<k: raise ValueError('too few training cases')
        res.append(pool[np.argsort(-a[pool,i],kind='stable')[:k]])
    return np.array(res)

def measure(a,tl,labels,indices,truth,pairs,k=10):
    if not np.isfinite(a).all(): raise ValueError('nonfinite attribution, audit first')
    if a.shape!=(len(tl),len(labels)): raise ValueError('misaligned labels')
    b=centered(a,tl)
    counts=np.stack([(tl[indices]==c).sum(axis=1) for c in np.unique(tl)])
    fixed=bool((np.ptp(counts,axis=1)==0).all())
    p,q=sums(a,indices),sums(b,indices)
    if fixed and not np.allclose(p-q,(p-q)[0],atol=1e-9,rtol=1e-8):
        raise ArithmeticError('constant-offset identity failed')
    y=standardized(truth)
    r=pair_stats(y,standardized(p),pairs)
    s=pair_stats(y,standardized(q),pairs)
    # In exact arithmetic both ranks are identical for fixed counts.
    # Fail closed if round-off/ties would change them.
    if fixed and not np.allclose(standardized(p),standardized(q),equal_nan=True,atol=1e-12):
        raise ArithmeticError('rank instability under fixed counts: check ties/round-off')
    valid=np.isfinite(r['D']) & np.isfinite(s['D'])
    return dict(pairs=len(pairs),joint=int(valid.sum()),fixed_counts=int(fixed),
                changed_topk=int((top(a,tl,labels,k)!=top(b,tl,labels,k)).any(axis=1).sum()),
                n_targets=len(labels),k=k,
                **{label+'_'+m:mean(d[m][valid]) for label,d in [('raw',r),('centered',s)]
                   for m in ['own','swap','D']})
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--k',type=int,default=10)
    args=p.parse_args()
    d=load(args.cache)
    with np.load(args.cache,allow_pickle=False) as f: tl=f['train_label']
    ix=np.array([min(np.flatnonzero(d['group']==g),key=lambda j:str(d['target_id'][j])) for g in np.unique(d['group'])])
    ids,lab,m=(d[key][ix] for key in ('target_id','label','margin'))
    gap=float(np.diff(np.percentile(m,[25,75]))[0]*.1)
    if gap<=0: raise ValueError('zero IQR')
    pairs=pair_indices(ids,lab,m,gap)
    if not len(pairs) or args.k<1: raise ValueError('no pairs or invalid k')
    print(measure(d['score'][:,ix],tl,lab,d['indices'],d['truth'][:,ix],pairs,args.k))
