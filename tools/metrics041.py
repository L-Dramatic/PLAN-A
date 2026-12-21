"""全精度先配对。输出中风险、预测和标准误用原尺度。"""
import numpy as np
from collections import defaultdict
from freeze041 import Ks,J,CONFIG,UNITS,check
from score041 import RULES
from forecast041 import HIST

def decide(a,b,reverse=False):
    if a is None or b is None:
        return "incomplete"
    if (a["hi"]<0 if reverse else a["lo"]>0) and b["lo"]>0:
        return "confirm"
    if (a["lo"]>0 if reverse else a["hi"]<0) or b["hi"]<0:
        return "refute"
    return "insufficient"


def stat(x,ids=None):
    ids=np.arange(len(x)) if ids is None else ids
    d=x[ids]
    v=d.mean()
    se=d.std(ddof=1)/np.sqrt(len(d))
    return dict(n=len(d),delta=v,se=se,lo=v-3*se,hi=v+3*se,neg=(d<0).sum(),pos=(d>0).sum(),
                tie=(d==0).sum(),minimum=d.min(),b_min=ids[d.argmin()],maximum=d.max(),b_max=ids[d.argmax()])


def contrast(a,b,ids=None):
    x,y=(a,b) if ids is None else (a[ids],b[ids])
    l,r=np.sqrt(x.mean()),np.sqrt(y.mean())
    return dict(**stat(a-b,ids),rmse_left=l,rmse_right=r,left_vs_right_pct=100*(l/r-1) if r else "NA",
                right_vs_left_pct=100*(r/l-1) if l else "NA")


def curves(bank,attr,mat,cols,pre):
    # mat: 512 x config x unit x k x field
    tables=defaultdict(list)
    Q=Ks[-1]
    def add(name,**row):
        tables[name].append(dict(bank=bank,attr=attr,**row))
    loss={}
    var={}
    for i,c in enumerate(CONFIG):
        for r in RULES:
            y=mat[:,i,:,:,cols.index("loss_"+r)]
            e=mat[:,i,:,:,cols.index("err_"+r)]
            v=J/(J-1)*(y-e**2)
            v[:,:,-1]=0
            loss[c+r]=y.mean(1)
            var[c+r]=v.mean(1)
            raw=mat[:,i,:,:,cols.index("loss_Orig")]
            if r=="Orig":
                for j,u in enumerate(UNITS[bank]):
                    loss[c+str(u)]=raw[:,j]
        for h,k in enumerate(Ks):
            data=mat[:,i,:,h]
            names=("small","bad","fallback","rank_clip","bridge_Orig","bridge_Ratio","bridge_Plug",
                   "floor","equal","clip","x_ties","y_ties","x_tied","y_tied")
            for prefix in (["","H_"] if i==0 else [""]):
                add("diagnostics",config=c if not prefix else "H",k=k,
                    min_abs_p=data[...,cols.index(prefix+"min_abs_p")].min(),
                    max_abs_F=data[...,cols.index(prefix+"max_abs_F")].max(),
                    **{n:int(data[...,cols.index(prefix+n)].sum()) if prefix+n in cols else "NA" for n in names})
    def curve(name,x,y):
        a,b=loss[x],loss[y]
        z=a-b
        row=[]
        for i,k in enumerate(Ks):
            s=contrast(a[:,i],b[:,i])
            row.append(s)
            add(name,left=x,right=y,k=k,**s)
            if name=="summary" and x[0]+y[0] in ("BA","CA"):
                v=var[x][:,i]-var[y][:,i]
                for label,d in (("Vq",v),("C",z[:,i]-v)):
                    add("mechanism",left=x,right=y,k=k,term=label,**stat(d))
        signs=np.sign(z[:,[0,-1]])
        for u in (-1,0,1):
            for v in (-1,0,1):
                add("signs",left=x,right=y,small=u,full=v,count=((signs[:,0]==u)&(signs[:,1]==v)).sum())
        add("endpoints",left=x,right=y,**stat(z[:,-1]-z[:,0]))
        cross=[str(i)+"-"+str(j) for i,j,p,q in zip(Ks,Ks[1:],row,row[1:])
               if p["delta"]*q["delta"]<0]
        neg=max([k for k,t in zip(Ks,row) if t["hi"]<0],default=0)
        pos=min([k for k,t in zip(Ks,row) if neg and k>neg and t["lo"]>0],default="NA")
        def direction(t):
            return "neg" if t["hi"]<0 else "pos" if t["lo"]>0 else "unclear"
        add("crossings",left=x,right=y,intervals="|".join(cross) or "NA",last_negative=neg or "NA",
            next_positive=pos,small=direction(row[0]),full=direction(row[-1]),
            zero="|".join(str(k) for k,t in zip(Ks,row) if t["delta"]==0) or "NA")
        return row

    for r in RULES:
        t={p:curve("summary",p[0]+r,p[1]+r) for p in ("AO","BO","BA","CA")}
        d=lambda a,b:loss[a+r]-loss[b+r]
        check(abs(d("B","A")-d("B","O")+d("A","O")).max()<1e-11,"budget identity")
        add("decision",rule=r,BA=decide(t["BA"][0],t["BA"][-1]),CA=decide(t["CA"][0],t["CA"][-1],True),
            small_A_B_O=int(t["BA"][0]["lo"]>0 and t["BO"][0]["hi"]<0),
            full_A_O_B=int(t["AO"][-1]["hi"]<0 and t["BO"][-1]["lo"]>0))
    for c in CONFIG:
        for x,y in [(r,"Orig") for r in RULES[1:]]+[("Ratio","Plug"),("Half","Ratio"),("Half","Plug")]:
            curve("comparison",c+x,c+y)
    curve("comparison","AOrig","BPlug")
    curve("comparison","APlug","BOrig")
    for field in pre[0]:
        if field in ("bank","attr","k","D","A","root"):
            continue
        rule,_,code=field.partition("_") if field!="linear_m" else (field,"","")
        xy=code.replace("0","O") if code not in ("","direct") else "CA"
        r=rule if code else "Orig"
        vals=loss[xy[0]+r]-loss[xy[1]+r]
        diffs=[]
        matches=[]
        for i,k in enumerate(Ks):
            fixed=pre[i][field]
            v=vals[:,i]
            s=stat(v-fixed)
            matches.append(int(np.sign(v.mean())==np.sign(fixed)))
            diffs.append(abs(s["delta"]))
            add("forecast",model=field,left=xy[0]+r,right=xy[1]+r,k=k,actual=v.mean(),
                forecast=fixed,match=matches[-1],**s)
        for part,ks in (("new",[160,224]),("old",HIST),("small",Ks[:-1]),("full",[Q]),("all",Ks)):
            ids=[Ks.index(k) for k in ks]
            add("mae",model=field,part=part,n=len(ids),matches=sum(matches[i] for i in ids),
                mae=np.mean([diffs[i] for i in ids]))
    if (bank,attr)==("cifar10","P"):
        for ix in range(35):
            typ,key=("full","all") if not ix else ("block",ix-1) if ix<=32 else ("unit",UNITS[bank][ix-33])
            suf=str(UNITS[bank][34-ix]) if ix>=33 else "Orig"
            ids=np.array([i for i in range(512) if typ!="block" or i//16!=key])
            ends=[contrast(loss["B"+suf][:,i],loss["A"+suf][:,i],ids) for i in (0,-1)]
            for k,v in zip([64,Q],ends):
                add("leave_one",drop=typ,key=key,keep=suf,k=k,decision=decide(*ends),**v)
        I=[Ks.index(k) for k in HIST]
        loss["Hard"]=np.where(np.array(Ks)<=192,loss["FPlug"],loss["FRatio"])
        for r in ("FRatio","FPlug","Hard"):
            x=loss["FHalf"][:,I]
            y=loss[r][:,I]
            for i,k in enumerate(HIST):
                add("fixed",left="FHalf",right=r,k=k,**contrast(x[:,i],y[:,i]))
            add("fixed",left="FHalf",right=r,k="equal8",**contrast(x.mean(1),y.mean(1)))
    return tables
