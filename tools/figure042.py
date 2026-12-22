"""统一坐标显示两种规则的副本效应与配对区间。"""
import math

def draw(rows,path):
    p=['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="560" viewBox="0 0 1040 560" font-family="sans-serif" fill="#152f46">',
       '<rect width="1040" height="560" fill="#fff"/>']
    def text(x,y,t,size=16,anchor="start",color="#152f46"):
        p.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{color}">{t}</text>')
    def line(x,y,u,v,c,w=1):
        p.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{c}" stroke-width="{w}"/>')
    text(28,37,"EK-FAC  /  30-model ensemble     ·     Third readout vs two",24)
    text(28,68,"Paired ΔMSE × 10⁻⁶   (±3 MCSE)      Negative favors three readouts",17)
    lo=math.floor(min(0,min(r["lo"]*1e6 for r in rows))/20)*20-20
    hi=math.ceil(max(0,max(r["hi"]*1e6 for r in rows))/20)*20+20
    x=lambda t:255+460*(t-lo)/(hi-lo)
    for t in range(lo,hi+1,20 if hi-lo<=300 else 40):
        line(x(t),105,x(t),500,"#dbe2ee")
        text(x(t),530,t,13,"middle")
    line(x(0),105,x(0),500,"#273c59",2)
    text(28,99,"Rows       Queries      Rule",15)
    text(755,99,"Difference  [interval]",15)
    for i,row in enumerate(rows):
        y=134+48*i
        if i%2==0:
            text(33,y+26,row["m"])
            text(112,y+26,row["k"])
            if i:
                line(23,y-25,1015,y-25,"#dde4ec")
        c="#17478b" if i%2==0 else "#b64c16"
        text(198,y+5,row["rule"],15,"middle",c)
        a,z,b=[row[k]*1e6 for k in ("lo","delta","hi")]
        line(x(a),y,x(b),y,c,3)
        for u in (a,b):
            line(x(u),y-6,x(u),y+6,c,2)
        p.append(f'<circle cx="{x(z)}" cy="{y}" r="5" fill="{c}"/>')
        text(755,y+5,f"{z:+.2f}  [{a:+.2f}, {b:+.2f}]",16,"start",c)
    path.write_bytes(("\n".join(p)+"\n</svg>\n").encode())
