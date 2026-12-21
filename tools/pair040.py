"""读回全量预测收据后才配对。直接损失与矩两条路径同时验收。"""
import numpy as np
from source040 import CHUNK,J,CONFIG,RULES,fields,block,check
from freeze040 import chunk,phase,receipt,CONTRASTS,MOVES,SWITCH


def paired(a,h):
    # [...,8,J] and [...,3,J] -> moments, [ref, rule, (error, loss)], direct paired contrasts
    check(a.shape[:-2]==h.shape[:-2] and a.shape[-2]==8 and h.shape[-2]==3 and
          a.shape[-1]==h.shape[-1] and np.isfinite(a).all() and np.isfinite(h).all(),"groups")
    e=a[...,None,:,:]-h[...,None,:]
    y=e*e
    d=np.stack([y[...,i,:]-y[...,j,:] for i,j in CONTRASTS],axis=-2)
    g=np.stack([a[...,i,:]-a[...,j,:] for i,j in (CONTRASTS[n] for n in MOVES)],axis=-2)
    t=h[...,1:,:]-h[...,0:1,:]
    err=0.
    avg=lambda u:u.mean(-1)
    for new,old in SWITCH:
        step=h[...,new,:]-h[...,old,:]
        for k,n in enumerate(MOVES):
            err=max(err,float(abs(d[...,new,n,:]-d[...,old,n,:]+2*g[...,k,:]*step).max()))
    moments=[]
    for j in range(2):
        v=t[...,j,:]
        cross=avg(e[...,0,:,:]*v[...,None,:])
        moments.extend([avg(v)[...,None],avg(v*v)[...,None],cross])
        rebuilt=avg(y[...,0,:,:])-2*cross+avg(v*v)[...,None]
        err=max(err,float(abs(rebuilt-avg(y[...,j+1,:,:])).max()),
                float(abs(avg(e[...,0,:,:])-avg(v)[...,None]-avg(e[...,j+1,:,:])).max()))
    moments.extend([avg(t[...,0,:]*t[...,1,:])[...,None],avg(g*g)])
    check(err<=1e-11,"shift identity")
    return np.concatenate(moments,axis=-1),np.stack([avg(e),avg(y)],-1),avg(d),err


def job(bank,plan,lock):
    pre=receipt("predict")["doc"]
    def run(i):
        mat,_,code=chunk("predict",bank,i,plan,pre["prior"])
        check(pre["blocks"][bank][i//CHUNK]==code,"prediction drift")
        ca,h=block(bank,plan[0],i)
        vals=np.stack([[z["out"][name]["vals"] for name in CONFIG] for z in ca])
        a=np.take(vals,[fields(False).index(k) for k in RULES],axis=-1)
        a=a.transpose(0,2,1,4,3).reshape(CHUNK,4,2,8,-1)
        H=np.stack([z["out"]["H"]["vals"] for z in h])
        refs=np.concatenate([H[:,None],mat["reference"]],axis=1)[...,fields(True).index("Orig")]
        refs=np.broadcast_to(refs.transpose(0,2,1,3)[:,:,None],(CHUNK,4,2,3,449))
        groups=[paired(a[...,k*J:(k+1)*J],refs[...,k*J:(k+1)*J]) for k in range(8)]
        mom,risk,d,err=zip(*groups)
        delta=np.stack(d,axis=3)
        check(abs(delta[:,:,:,7,:,0]-mat["coeff"][...,0]).max()<=1e-11,"Q D")
        return dict(moment=np.stack(mom,axis=3),risk=np.stack(risk,axis=3),delta=delta),dict(error=max(err))
    return run


if __name__=="__main__":
    phase("pair",job)
