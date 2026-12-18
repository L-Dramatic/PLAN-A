"""Training ID perturbation diagnostic. Keep label blocks and target IDs fixed."""
import numpy as np
import argparse
from pathlib import Path
from swap import pair_stats,standardized,mean,pair_indices,write_rows
from class_offsets import top
from diagnose_lds import load

def perm(tl,seed):
    g=np.random.default_rng(seed)
    p=np.arange(len(tl))
    for c in np.unique(tl):
        t=np.flatnonzero(tl==c)
        p[t]=g.permutation(t)
    return p

def rows(a,tl,labels,idx,truth,pairs,num=32,k=10):
    if not np.isfinite(a).all(): raise ValueError('audit nonfinite scores first')
    mask=np.zeros((len(idx),len(a)))
    mask[np.arange(len(idx))[:,None],idx]=1.
    y=standardized(truth)
    orig=top(a,tl,labels,k)
    res=[]
    for repeat in range(-1,num):
        seed=12000+repeat if repeat>=0 else None
        z=perm(tl,seed) if repeat>=0 else np.arange(len(tl))
        b=a[z]
        new=top(b,tl,labels,k)
        hit=(orig[:,:,None]==new[:,None,:]).any(axis=2).sum(axis=1)
        s=pair_stats(y,standardized(mask@b),pairs)
        res.append(dict(seed=seed if seed is not None else 'original',n_targets=len(labels),
                        k=k,mean_topk_overlap=mean(hit),pairs=len(pairs),used=int(np.isfinite(s['D']).sum()),
                        **{m:mean(s[m]) for m in ['own','swap','D']}))
    return res
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--repeats',type=int,default=32)
    args=p.parse_args()
    if args.out.exists() or args.repeats<1: p.error('new CSV path and positive repeats required')
    d=load(args.cache)
    with np.load(args.cache,allow_pickle=False) as f: tl=f['train_label']
    ix=np.array([min(np.flatnonzero(d['group']==g),key=lambda j:str(d['target_id'][j])) for g in np.unique(d['group'])])
    ids,l,m=(d[key][ix] for key in ('target_id','label','margin'))
    gap=.1*float(np.diff(np.percentile(m,[25,75]))[0])
    pairs=pair_indices(ids,l,m,gap)
    if not len(pairs) or gap<=0: raise ValueError('no matches or zero IQR')
    write_rows(args.out,rows(d['score'][:,ix],tl,l,d['indices'],d['truth'][:,ix],pairs,args.repeats))
