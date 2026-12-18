"""Use only exploration caches. Gather comparable descriptive outputs in a new folder."""
import argparse, json, csv
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from diagnose_lds import run,load
from swap import analyze,write_rows
from class_offsets import measure
from permute_rows import rows

def main(paths,out,repeats=32):
    with threadpool_limits(limits=1):
        out.mkdir(exist_ok=False,parents=True)
        result, pair_ids=analyze(paths,out/'swap',return_pair_ids=True)
        gap=result['gap']
        table=[]
        for name,path in paths.items():
            old=run(path,out/('original_'+name),gap)
            d=load(path)
            with np.load(path,allow_pickle=False) as z: tl=z['train_label']
            # 沿用原匹配中跨方法共同有效的对，不剔除后重新匹配。
            # 置换、中心化、同类 top-k 也都只在这些对的端点上比较。
            positions={tid:i for i,tid in enumerate(d['target_id'])}
            pick=np.array([positions[tid] for tid in pair_ids.flat],dtype=int)
            pairs=np.arange(len(pick)).reshape(-1,2)
            l=d['label'][pick]
            a=d['score'][:,pick]
            arg=(a,tl,l,d['indices'],d['truth'][:,pick],pairs)
            row=dict(method=name,original_joint_targets=old['coverage']['joint']['targets'],
                original_joint_groups=old['coverage']['joint']['groups'],
                original_own=old['joint_group_weighted']['own']['mean'],
                original_same=old['joint_group_weighted']['same']['mean'],
                original_cross=old['joint_group_weighted']['cross']['mean'],
                official_max_error=old.get('official_check',{}).get('max_abs_error'),
                official_status_mismatch=old.get('official_check',{}).get('invalid_status_disagreements'),
                pair_eligible=result['eligible_pairs'],pair_joint=result['joint_pairs'],
                top10_targets=len(pick),D=result['methods'][name]['D'],
                centered_D=None,perm_own=None,perm_D=None,top10_kept=None,status='audit_invalid_columns')
            if len(pairs) and np.isfinite(a).all():
                offset=measure(*arg)
                write_rows(out/('offset_'+name+'.csv'),[offset])
                pp=rows(*arg,num=repeats)
                write_rows(out/('permuted_'+name+'.csv'),pp)
                if offset['joint']==len(pairs) and all(r['used']==len(pairs) for r in pp):
                    row.update(centered_D=offset['centered_D'],
                       perm_own=np.mean([r['own'] for r in pp[1:]]),
                       perm_D=np.mean([r['D'] for r in pp[1:]]),
                       top10_kept=np.mean([r['mean_topk_overlap'] for r in pp[1:]]),
                       status='descriptive_check_official_errors')
            table.append(row)
        write_rows(out/'summary.csv',table)
        print('Read',out/'summary.csv','and',out/'swap'/'summary.json')
        print('Check identities, matching and invalid counts before cross-method comparisons.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--repeats',type=int,default=32)
    args=parser.parse_args()
    paths={p.parent.name:p for p in sorted(args.root.glob('*/cache.npz'))}
    if not paths or args.repeats<1: parser.error('need */cache.npz and positive repeats')
    main(paths,args.out,args.repeats)
