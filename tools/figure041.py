"""两张图分别显示追加策略与冻结预报。横轴为对数查询规模。"""
from math import log2

def draw(t,path):
    def rows(table,**where):
        return [r for r in t[table] if r["bank"]=="cifar10" and r["attr"]=="P"
                and all(r[k]==v for k,v in where.items())]
    body=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1050 750" font-family="sans-serif" font-size="15" fill="#20344a">',
          '<rect width="1050" height="750" fill="#fff"/>']
    def label(x,y,text,color="#20344a",anchor="start",size=15):
        body.append(f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{anchor}" font-size="{size}">{text}</text>')
    def line(x,y,u,v,color,dash=""):
        body.append(f'<path d="M{x:.3f},{y:.3f} L{u:.3f},{v:.3f}" stroke="{color}" stroke-width="1.7" stroke-dasharray="{dash or "none"}"/>')
    label(26,31,"CIFAR-10   /   ResNet-9   /   TRAK-10     ·     Orig vs Hout     ·     ΔMSE × 10⁻⁶    (±3 MCSE)",size=20)
    for n,(title,items) in enumerate([
        ("01   Equal extra budget   ·   B − A above zero favors more subsets",[("BA","#116c9a"),("AO","#92703f"),("BO","#784b98")]),
        ("02   Third replica at m = 48   ·   C − A above zero favors two replicas",[("CA","#116c9a"),("main","#c7502a"),("Orig_direct","#368052")])]):
        top=100+345*n
        label(26,top-31,title,size=18)
        series=[]
        for i,(key,color) in enumerate(items):
            pre=len(key)>2
            data=rows("forecast",model=key) if pre else rows("summary",left=key[0]+"Orig",right=key[1]+"Orig")
            label(610+140*i,top-31,{"main":"frozen theory","Orig_direct":"direct interp."}.get(key," − ".join(key)),color)
            series.append((data,pre,color))
        vals=[r[k]*1e6 for data,pre,_ in series for r in data for k in (["forecast"] if pre else ["lo","hi"])]+[0]
        span=max(vals)-min(vals) or 1
        y=lambda z:top+219*(max(vals)-z)/span
        x=lambda k:98+895*log2(k/64)/log2(2000/64)
        for j in range(6):
            z=min(vals)+j*span/5
            line(90,y(z),1000,y(z),"#e3e8ed")
            label(80,y(z)+5,f"{z:.1f}",anchor="end")
        line(90,y(0),1000,y(0),"#8896a3")
        for r in series[0][0]:
            label(x(r["k"]),top+250,r["k"],anchor="middle")
        label(530,top+275,"queries (log scale)",anchor="middle")
        for j,(data,pre,color) in enumerate(series):
            prev=None
            for r in data:
                u=x(r["k"])
                v=y(r["forecast" if pre else "delta"]*1e6)
                if prev:
                    line(*prev,u,v,color,("8 5" if j==1 else "2 4") if pre else "")
                if not pre:
                    line(u,y(r["lo"]*1e6),u,y(r["hi"]*1e6),color)
                    body.append(f'<circle cx="{u}" cy="{v}" r="3.6" fill="{color}"/>')
                prev=(u,v)
    path.write_bytes(("\n".join(body)+"\n</svg>\n").encode())
