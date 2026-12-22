"""Create row and replica choices only. Do not serialize identities to public tables."""
from hashlib import sha256
import numpy as np

def halves42(t):
    p=np.random.default_rng([0,7,t]).permutation(40)
    return np.sort(p[:20]),np.sort(p[20:])

def replay42(m,r):
    rng=np.random.default_rng([0,r,m,1,1])
    for b in range(200):
        ref,held=halves42(b)
        rows=rng.choice(300,size=m,replace=False)
        seeds=rng.choice(held,size=r,replace=False)
        yield b,ref,rows,seeds

def paired42(b):
    ref,held=halves42(420000+b)
    rows=np.random.default_rng([42,0,b]).permutation(300)[:200]
    seeds=np.random.default_rng([42,1,b]).permutation(held)[:3]
    rng=np.random.default_rng([42,2,b])
    groups=np.stack([rng.choice(2000,size=64,replace=False) for _ in range(64)])
    return ref,rows,seeds,groups

def signatures42():
    hr,hp,hq=sha256(),sha256(),sha256()
    def add(h,*xs):
        for x in xs:
            h.update(np.asarray(x,dtype='<i8').tobytes(order='C'))
    for m in (50,200):
        for r in (2,3):
            for b,ref,rows,seeds in replay42(m,r):
                assert not np.intersect1d(ref,seeds).size
                assert len(set(rows))==m and len(set(seeds))==r
                add(hr,m,r,b,ref,rows,seeds)
    for b in range(512):
        ref,rows,seeds,groups=paired42(b)
        assert len(set(ref))==20 and not np.intersect1d(ref,seeds).size
        assert len(set(rows))==200 and len(set(seeds))==3
        assert groups.shape==(64,64) and all(len(set(x))==64 for x in groups)
        add(hp,b,ref,rows,seeds)
        add(hq,b,groups)
    return (hr.hexdigest(),hp.hexdigest(),hq.hexdigest())

if __name__=='__main__':
    print(*signatures42(),sep='\n')
