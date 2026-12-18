"""对同序探索缓存做同类、不复用、双向交换。输出描述量，不做显著性推断。"""
from pathlib import Path
import csv, json, argparse
import numpy as np
from diagnose_lds import load, norm_ranks, digest

def pair_indices(ids, labels, margins, gap):
    if not (np.isfinite(gap) and gap >= 0):
        raise ValueError('gap must be finite and nonnegative')
    pairs = []
    for label in np.unique(labels):
        order = sorted(np.flatnonzero(labels == label), key=lambda i:(margins[i],str(ids[i])))
        # For an absolute distance on a line, crossed or nested pairs can be
        # uncrossed into consecutive pairs without increasing cost or max distance.
        dp = [(0,0.,()) for _ in range(len(order)+2)]
        for k in range(len(order)-2,-1,-1):
            i,j = order[k:k+2]
            dist = float(margins[j])-float(margins[i])
            best = dp[k+1]
            if dist <= gap:
                n,c,pp = dp[k+2]
                take = (n+1,c+dist,((int(i),int(j)),)+pp)
                if take[0]>best[0] or (take[0]==best[0] and take[1]<=best[1]):
                    best = take
            dp[k] = best
        pairs.extend(dp[0][2])
    return np.array(pairs,dtype=int).reshape(-1,2)

def standardized(x):
    return norm_ranks(np.asarray(x,dtype=float))[0]

def pair_stats(y,p,pairs):
    i,j=pairs.T
    dot=lambda a,b: np.einsum('ij,ij->j',a,b)
    y1,y2,p1,p2=y[:,i],y[:,j],p[:,i],p[:,j]
    own=(dot(y1,p1)+dot(y2,p2))/2
    swap=(dot(y1,p2)+dot(y2,p1))/2
    dy,dp=y1-y2,p1-p2
    scale=np.linalg.norm(dy,axis=0)*np.linalg.norm(dp,axis=0)/2
    diff=dot(dy,dp)/2
    if not np.allclose(own-swap,diff,equal_nan=True,atol=1e-12):
        raise ArithmeticError('swap identity failed')
    angle=np.divide(diff,scale,out=np.full_like(diff,np.nan),where=scale>1.e-14)
    return dict(own=own,swap=swap,D=diff,truth_corr=dot(y1,y2),pred_corr=dot(p1,p2),
                scale=scale,direction_cos=angle)

def write_rows(path,rows):
    if not rows: raise ValueError('no rows')
    with open(path,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def mean(v):
    v=np.asarray(v,float)
    return float(np.mean(v[np.isfinite(v)])) if np.isfinite(v).any() else None

def sums(score,ix):
    return np.stack([score[r].sum(axis=0,dtype=np.float64) for r in ix])

def analyze(files,out,gap=None,*,return_pair_ids=False):
    if not files: raise ValueError('no methods')
    ds={k:load(v) for k,v in files.items()}
    first=next(iter(ds.values()))
    for name,d in ds.items():
        for k in ('target_id','indices','label','group','margin','truth'):
            if not np.array_equal(first[k],d[k],equal_nan=d[k].dtype.kind=='f'):
                raise ValueError(f'{name}: inconsistent {k}, align before comparing')
        if d['score'].shape != first['score'].shape: raise ValueError('inconsistent score shapes')
    extra={}
    for k,path in files.items():
        with np.load(path,allow_pickle=False) as f:
            if len(files)>1:
                if 'train_id' not in f:
                    raise ValueError('multi-method comparisons require train_id in every cache')
                tid=f['train_id']
                if tid.shape!=(first['score'].shape[0],) or len(np.unique(tid))!=len(tid):
                    raise ValueError('train_id must correspond to unique ordered training rows')
            for field in ['train_id','train_label','runner_up']:
                if field not in f: continue
                x=f[field]
                if field=='runner_up': x=x[f['explore'].astype(bool)]
                if field in extra and not np.array_equal(extra[field],x):
                    raise ValueError(f'{k}: inconsistent {field}')
                extra[field]=x
    # One stable representative per group, chosen without looking at truth.
    ix=np.array([min(np.flatnonzero(first['group']==g),key=lambda q:str(first['target_id'][q]))
                 for g in np.unique(first['group'])])
    ids,labels,m=(first[k][ix] for k in ('target_id','label','margin'))
    if gap is None:
        gap=float(.1*np.diff(np.percentile(m,[25,75]))[0])
        if gap<=0: raise ValueError('zero IQR')
    pairs=pair_indices(ids,labels,m,gap)
    if len(pairs)==0: raise ValueError('no eligible pairs')
    y=standardized(first['truth'][:,ix])
    pred={}
    for name,d in ds.items():
        a=d['score'][:,ix]
        pred[name]=sums(a,d['indices'])
        pred[name][:,~np.isfinite(a).all(axis=0)]=np.nan
    stats={k:pair_stats(y,standardized(v),pairs) for k,v in pred.items()}
    keep=np.logical_and.reduce([np.isfinite(s['D']) for s in stats.values()])
    # Class counts are diagnostic only. A constant count must not drop other methods.
    if 'train_label' in extra:
        if '_class_count' in stats: raise ValueError('reserved name')
        tl=extra['train_label']
        if tl.shape!=(first['score'].shape[0],): raise ValueError('train_label must align with score')
        if not np.isin(labels,tl).all(): raise ValueError('labels not found in train_label')
        counts=(tl[first['indices'],None]==labels[None,None,:]).sum(axis=1)
        stats['_class_count']=pair_stats(y,standardized(counts),pairs)
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    base=dict(gap=float(gap),groups=len(ix),eligible_pairs=len(pairs),joint_pairs=int(keep.sum()),
              hashes={k:digest(v) for k,v in files.items()},methods={},
              status='descriptive' if keep.any() else 'no_common_pairs')
    rows=[]
    for k,s in stats.items():
        valid=keep & np.isfinite(s['D'])
        base['methods'][k]={**{v:mean(arr[valid]) for v,arr in s.items()},
            'used':int(valid.sum()),'positive_D':int((s['D'][valid]>1.e-12).sum()),
            'negative_D':int((s['D'][valid]<-1.e-12).sum()),
            'valid_angles':int(np.isfinite(s['direction_cos'][valid]).sum())}
        for t,(i,j) in enumerate(pairs):
            r=dict(method=k,i=ids[i],j=ids[j],label=labels[i],gap=abs(m[i]-m[j]),common=int(keep[t]),used=int(valid[t]))
            if 'runner_up' in extra:
                v=extra['runner_up'][ix]
                r.update(runner_i=v[i],runner_j=v[j])
            r.update({f:arr[t] for f,arr in s.items()})
            rows.append(r)
    write_rows(out/'pairs.csv',rows)
    (out/'summary.json').write_text(json.dumps(base,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    if return_pair_ids:
        return base, ids[pairs[keep]]
    return base

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cache',nargs='+',required=True,help='method=path.npz [...]')
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--gap',type=float)
    args=ap.parse_args()
    files=dict(t.split('=',1) for t in args.cache)
    if len(files)!=len(args.cache): ap.error('duplicate method names')
    print(json.dumps(analyze(files,args.out,args.gap),indent=2))
