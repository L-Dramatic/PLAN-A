from hashlib import sha256
import numpy as np

K=(64,128,160,192,224,256,384,512,1024,2000)
CFG=((32,2),(48,2),(32,3),(48,3),(64,3))
B,J,Q=512,64,2000

def plan41(R,M):
    src=np.tile(np.arange(R,dtype=np.int64),(M,1))
    qs=np.tile(np.arange(Q,dtype=np.int64),(J,1))
    h=[sha256() for _ in range(3)]
    for b in range(B):
        mask=np.random.default_rng([41,R,b,0]).permutation(M)
        ix=np.random.default_rng([41,R,b,1]).permuted(src,axis=1)
        ids=np.random.default_rng([41,R,b,2]).permuted(qs,axis=1)
        rows=np.sort(mask[64:])
        h[0].update(np.r_[b,mask,ix[:,:5].ravel()].astype('<i8').tobytes())
        h[1].update(ids.astype('<i4').tobytes())
        h[2].update(np.r_[b,rows].astype('<i8').tobytes())
        ids_of=lambda j,r: (R*j[:,None]+ix[j,:r]).ravel()
        sets=[set(ids_of(mask[:m],r)) for m,r in CFG]
        ref=(R*rows[:,None]+ix[rows,5:]).ravel()
        assert [len(s) for s in sets]==[64,96,96,144,192]
        assert sets[1]&sets[2]==sets[0]
        assert sets[1]|sets[2] <= sets[3] <= sets[4]
        assert len(sets[1]|sets[2])==128 and sets[4].isdisjoint(ref)
        assert np.unique(ref).size==(M-64)*(R-5)
        assert not np.isin(rows,mask[:64]).any()
    return [x.hexdigest() for x in h]

if __name__=='__main__':
    for R,M in [(40,300),(20,400)]:
        print(R,M)
        print(*plan41(R,M),sep='\n')
