"""独立从基础量恢复倍率、回退、桥接与裁剪，仅使用标准库。"""
from math import asin,pi,sin,sqrt

RULES="Orig Ratio Num Beta Med Plug P99 Skip Ratio3".split()


def replay(row,reference=False):
    def clip(x):
        return max(-1.,min(1.,x))
    def number(k):
        return float(row[k])
    n,k,p,t=map(number,("N","K","p","theta"))
    m,r=int(row["m"]),int(row["r"])
    s=n+3*(n-k)/(m-2)
    tiny=abs(p)<=1e-12
    f=1. if tiny else t/p
    ans=dict(s=s,F=f,small=int(tiny))
    mult=dict(Orig=f)
    if not reference:
        c=number("chat")
        bad=not 0<=c<1
        invalid=row["lam"]=="NA" or number("lam")<0
        g0,j0=number("G0"),number("J0")
        mult.update({name:f for name in ("Ratio","Num","Beta","Med","Plug","Ratio3")})
        ans.update(bad=int(bad),badlam=int(invalid),small3=0,clip_num=0,clip_den=0)
        def simple(z):
            return f/(1+z/(2*m-2)+.75*z*z*(1/(m-1)+1/(m*r-m)))
        if not tiny and not invalid:
            mult["Med"]=simple(number("lam")/r)
        if not tiny and not bad:
            g,j=number("G"),number("J")
            a,b=t/g,p/g0
            a,b=a*(1-a*a*j/g),b*(1-b*b*j0/g0)
            ans.update(clip_num=int(abs(a)>1),clip_den=int(abs(b)>1),small3=int(abs(clip(b))<=1e-12))
            mult.update(Ratio=f*(g0/g),Num=f/g,Beta=simple(c/(1-c)),Plug=(1-c)**(-.5))
            if not ans["small3"]:
                mult["Ratio3"]=clip(a)/clip(b)
        mult["Skip"]=f
    for key,v in mult.items():
        z=n if key=="Skip" else s
        y=2*sin(clip(z)*pi/6)*v
        ans["mult_"+key]=v
        ans["bridge_"+key]=int(abs(y)>1)
        ans[key]=asin(clip(y)/2)*6/pi
    ans["rank_clip"]=int(abs(s)>1)
    if not reference:
        ans["P99"]=.99*ans["Orig"]
    return ans
