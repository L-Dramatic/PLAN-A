"""从主表绘制三种参考下的同规则副本差，横轴为预设离散网格。"""
import csv


def draw(folder):
    with (folder/"summary.csv").open() as f:
        data={(t["H"],t["left"],int(t["k"])):t for t in csv.DictReader(f)
              if t["bank"]=="cifar10" and t["attr"]=="P" and t["m"]=="64"}
    ks=(64,128,192,256,384,512,1024,2000)
    colors=["#a43e18","#155c9c","#087461"]
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1260" height="515" viewBox="0 0 1260 515">',
           '<title>第三份读出对完整 Spearman LDS 均方误差的影响</title>',
           '<rect width="1260" height="515" fill="#fafafa"/>',
           '<g font-family="Arial, Microsoft YaHei, sans-serif" fill="#162936">']
    def label(x,y,text,size=15,weight=400,align="start",color="#162936"):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{align}">{text}</text>')
    def line(x,y,u,v,color,w=1):
        parts.append(f'<path d="M{x:.3f},{y:.3f} L{u:.3f},{v:.3f}" stroke="{color}" stroke-width="{w}"/>')
    label(32,38,"第三份读出会降低评测误差吗？",26,700)
    label(32,67,"CIFAR-10 · TRAK-10 · 64 个子集     ΔMSE（三份减两份，×10⁻⁶）",16)
    for j,(rule,color) in enumerate(zip(["Orig","Ratio","Plug"],colors)):
        x=860+125*j
        line(x,42,x+31,42,color,3)
        label(x+38,47,rule,17,600,color=color)
    low=min(float(t["lower"])*1e6 for t in data.values())
    high=max(float(t["upper"])*1e6 for t in data.values())
    bot=min(-200,int(low//50)*50)
    top=max(50,int(-(-high//50))*50)
    Y=lambda v:130+272*(top-v)/(top-bot)
    for i,(ref,title) in enumerate([("Hout","排除候选行"),("Hrand","等尺寸随机删行"),("H0","原全行参考")]):
        x0=70+408*i
        label(x0,108,ref+"   "+title,18,700)
        for v in range(bot,top+1,50):
            line(x0-4,Y(v),x0+351,Y(v),"#657685" if v==0 else "#d6dfe4",1.6 if v==0 else 1)
            label(x0-10,Y(v)+5,str(v),13,400,"end")
        for j,(rule,color) in enumerate(zip(["Orig","Ratio","Plug"],colors)):
            pts=[]
            for l,k in enumerate(ks):
                x=x0+11+46*l
                if j==0:
                    label(x,427,str(k),13,400,"middle")
                x+=4*(j-1)
                t=data[ref,rule+"3",k]
                a,b,y=[Y(float(t[u])*1e6) for u in ("lower","upper","delta")]
                line(x,a,x,b,color,1.5)
                for w in (a,b):
                    line(x-2,w,x+2,w,color)
                pts.append(f"{x},{y:.3f}")
                parts.append(f'<circle cx="{x}" cy="{y:.3f}" r="3.3" fill="{color}"/>')
            dash=['',' stroke-dasharray="7 3"',' stroke-dasharray="2 3"'][j]
            parts.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{color}" stroke-width="2.2"{dash}/>')
    label(630,463,"查询数 k（预定网格等距排列）",16,600,"middle")
    label(630,494,"零线以下表示改善。误差棒为配对 ±3 MCSE。各规则略作水平错位，连线仅辅助阅读。",15,400,"middle")
    (folder/"risk.svg").write_text("\n".join(parts+["</g></svg>",""]),encoding="utf8",newline="\n")
