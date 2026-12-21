"""040 预定统计，数组维度依次为 b、归因单元、其余实验条件。"""
import numpy as np
from metrics039 import stats,decide
from freeze040 import CONTRASTS,MOVES,SWITCH,AXES
from source040 import B,CHUNK,Ks,Q,J,REFS,RULES,check

IDS=np.arange(B)
LABELS=("zero","old","score","cov","curve","zero","old","score","cov","zero","curve")


def ci(d):
    s=stats(d,IDS)
    return {k:s[k] for k in ("delta","mcse","lower","upper")}


def div(x,y):
    return x/y if y else "NA"


def mechanism(risk,k):
    avg,loss=risk[...,0],risk[...,1]
    v=(loss-avg**2)*J/(J-1) if k<Q else np.zeros_like(loss)
    return v,loss-v


def movement(g,t,g2,t2,gt,old,d):
    x,y=g.mean(),t.mean()
    a,b=np.sqrt(g2.mean()),np.sqrt(t2.mean())
    z=gt.mean()
    shift=d.mean()
    err=max(abs(shift+2*z),abs(shift)-2*a*b)
    check(err<=1e-11 and abs(d+2*gt.mean(1)).max()<=1e-11,"movement")
    return dict(mean_g=x,mean_t=y,rms_g=a,rms_t=b,mean_gt=z,location=-2*x*y,
                covariance=-2*(z-x*y),bound=2*a*b,min_rms=div(abs(old.mean()),2*a),
                uniform=div(old.mean(),2*x),**ci(d))


def compare(d,loss,ids=IDS):
    z=stats(d.mean(1),ids)
    l,r=np.sqrt(loss.mean((0,1)))
    return dict(**z,rmse_left=l,rmse_right=r,change_pct=100*(l/r-1) if r else "NA",
                verdict="improve" if z["upper"]<0 else "harm" if z["lower"]>0 else
                        "unchanged" if np.all(d==0) else "uncertain")


def endpoints(t,key,units,d,loss):
    decisions=[]
    for group,j in [("none",-1)]+[("unit",u) for u in units]+[("block",b) for b in range(B//CHUNK)]:
        ids=IDS[IDS//CHUNK!=j] if group=="block" else IDS
        col=np.array(units)!=j if group=="unit" else slice(None)
        sides=[compare(d[ids][:,col,k],loss[ids][:,col,k],ids) for k in (0,7)]
        v=decide(*sides)
        decisions.append(v)
        for k,s in zip((64,Q),sides):
            t["leave_one"].append(dict(**key,kind=group,omitted=j,k=k,decision=v,**s))
    return dict(decision=decisions[0],changes=sum(x!=decisions[0] for x in decisions))


def process(t,bank,attr,units,m,mom,risk,d,coeff,pred):
    # risk [B,2,8,3,8,2], d [B,2,8,3,12], coeff [B,2,3,6], pred [B,2,3,8,11]
    main=None
    base=dict(bank=bank,attr=attr,m=m)
    if (bank,attr,m)==("cifar10","P",64):
        main=endpoints(t,dict(**base,H="Hout"),units,d[:,:,:,1,0],risk[:,:,:,1,:,1][...,[4,0]])
    loss=risk[...,1]
    check(abs(d-np.stack([loss[...,a]-loss[...,b] for a,b in CONTRASTS],-1)).max()<=1e-11,"order")
    check(np.all(coeff[...,3]==0),"H cancellation")
    for j,H in enumerate(REFS):
        key=dict(**base,H=H)
        vq,cond=zip(*(mechanism(risk[:,:,i,j],k) for i,k in enumerate(Ks)))
        vm,cm=[(np.stack(p,axis=2)[...,4:]-np.stack(p,axis=2)[...,:4]).mean(1) for p in (vq,cond)]
        dm=d[:,:,:,j,:4].mean(1)
        check(abs(vm+cm-dm).max()<=1e-11,"J identity")
        for n,(a,b) in enumerate(CONTRASTS):
            pair=dict(**key,left=AXES[a],right=AXES[b])
            curve=[]
            for i,k in enumerate(Ks):
                stats1=compare(d[:,:,i,j,n],loss[:,:,i,j][...,[a,b]])
                row=dict(**pair,k=k,**stats1)
                if n>=4:
                    t["comparison"].append(row)
                    continue
                curve.append(row)
                t["summary"].append(row)
                for component,z in [("Vq",vm[:,i,n]),("C",cm[:,i,n]),("C_minus_Q",cm[:,i,n]-cm[:,-1,n]),
                                    ("slope",vm[:,i,n]/(1/k-1/Q) if k<Q else None)]:
                    t["mechanism"].append(dict(**pair,k=k,component=component,
                        **(ci(z) if z is not None else dict.fromkeys(("delta","mcse","lower","upper"),"NA"))))
            if n<4:
                changes=[f"{Ks[i-1]}-{Ks[i]}"+(" up" if curve[i]["delta"]>0 else " down")
                         for i in range(1,8) if curve[i-1]["delta"]*curve[i]["delta"]<0]
                last=max([r["k"] for r in curve if r["upper"]<0],default=0)
                nxt=min([r["k"] for r in curve if last and r["k"]>last and r["lower"]>0],default=0)
                t["crossings"].append(dict(**pair,intervals="|".join(changes) or "NA",
                        last_negative=last or "NA",next_positive=nxt or "NA"))
                sign=np.sign(dm[:,: ,n])
                for x in (-1,0,1):
                    for y in (-1,0,1):
                        t["signs"].append(dict(**pair,small=x,full=y,count=int(((sign[:,0]==x)&(sign[:,-1]==y)).sum())))
        invalid=int(coeff[:,:,j,5].sum())
        for l,method in enumerate(LABELS):
            label,z=("total",dm) if l<5 else ("Vq",vm) if l<9 else ("C",cm)
            q=dict(**key,target=label,method=method)
            errors=[]
            for i,k in enumerate(Ks):
                a=z[:,i,0]
                y=pred[:,:,j,i,l].mean(1)
                result=dict.fromkeys(("forecast","delta","mcse","lower","upper"),"NA") if invalid else dict(forecast=y.mean(),**ci(a-y))
                t["forecast"].append(dict(**q,k=k,invalid=invalid,actual=a.mean(),**result))
                if k<Q and not invalid:
                    errors.append(abs(result["delta"]))
            t["mae"].append(dict(**q,invalid=invalid,mae=np.mean(errors) if not invalid else "NA"))
    for i,k in enumerate(Ks):
        v=mom[:,:,i]
        for l,n in enumerate(MOVES):
            a,b=CONTRASTS[n]
            g=risk[:,:,i,0,a,0]-risk[:,:,i,0,b,0]
            gt=[0,v[...,2+a]-v[...,2+b],v[...,12+a]-v[...,12+b]]
            steps=[0,v[...,0],v[...,10]]
            var=[v[...,1],v[...,11],v[...,1]+v[...,11]-2*v[...,20]]
            check(var[-1].min()>=-1e-15,"reference rms")
            shifts=[]
            for s,(new,old) in enumerate(SWITCH):
                prev=d[:,:,i,old,n]
                shift=(d[:,:,i,new,n]-prev).mean(1)
                shifts.append(shift)
                t["movement"].append(dict(**base,k=k,left=AXES[a],right=AXES[b],new=REFS[new],old=REFS[old],
                    **movement(g,steps[new]-steps[old],v[...,21+l],var[s],gt[new]-gt[old],prev,shift)))
            check(abs(shifts[0]-shifts[1]-shifts[2]).max()<=1e-11,"switch sum")
    return main
