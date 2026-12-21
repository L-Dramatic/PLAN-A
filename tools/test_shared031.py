"""031 仅合成验收，可直接执行写入验收收据。"""
import inspect
import itertools as it
import math
import tempfile
import unittest
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from freeze031 import (OUT,table,balance,plans,moments,scripts,confirm)
from forecast031 import population
from predict031 import score,one,counts,block,coefficient
from metrics031 import gate,stats,verdict


def canonical(t):
    seq = list(dict.fromkeys(t))
    return tuple(seq.index(i) for i in t)


def equal(t):
    return sum(a==b for a,b in it.combinations(t,2))


class Tests(unittest.TestCase):
    def test_patterns(self):
        for r,n in [(2,2),(5,52)]:
            R = 5
            d,p,e = table(R,r)
            K = R**5
            actual = Counter(canonical(t) for t in it.product(range(R),repeat=r))
            ordered = sorted(actual,key=lambda x:(equal(x),x))
            self.assertEqual(len(p),n)
            self.assertEqual(list(map(tuple,p)),ordered)
            self.assertEqual(list(d),list(map(equal,ordered)))
            start = 0
            for j,t in enumerate(ordered):
                self.assertEqual(e[j]-start,actual[t]*(K//R**r))
                for z in [start,e[j]-1]:
                    self.assertEqual(np.searchsorted(e,z,side="right"),j)
                start=e[j]
            self.assertEqual(start,K)
            self.assertAlmostEqual(sum(equal(t)*n for t,n in actual.items())/R**r,r*(r-1)/(2*R))
        self.assertEqual(counts(np.array([1]),np.array([[8,8,8,1,1]]))["D"],4)
        self.assertEqual(list(balance(np.array([3,3,2]),np.array([0,2,1]),30,0)),[10,20,0])
        _,group,_ = next(plans(5,7))
        for w,l,n in group:
            self.assertTrue((np.diff(np.sort(n,1),axis=1)>0).all())

    def test_exact_D(self):
        for R,m,r,expected in [(40,250,2,(6.25,6.09375,.1875)),(40,100,5,(25,24.375,1.36171875)),
                               (20,250,2,(12.5,11.875,.25)),(20,100,5,(50,47.5,2.5))]:
            self.assertEqual(tuple(moments(R,m,r).values()),expected)

    def test_exhaustive(self):
        # 独立枚举编号、位置子集、平移及置换。线性项均满足相应的中心化。
        for R,m,r in [(3,2,2),(5,3,5)]:
            u = np.arange(R)-(R-1)/2
            eps = np.stack([u,-2*u])
            eta = .7*np.mean(eps**2)
            beta = -R*eta/((R-1)*m*r*(r-1))
            K = R**5
            seq = list(it.product(range(R),repeat=r))
            groups = defaultdict(list)
            def value(s,t):
                return (2*s-1)+(.4+s)*np.mean(eps[s,list(t)])-.35*np.mean(
                    [eps[s,i]*eps[s,j] for i,j in it.combinations(t,2)])
            for t in seq:
                groups[canonical(t)].extend(value(s,t) for s in range(2))
            order = sorted(groups,key=lambda t:(equal(t),t))
            slots = [t for t in order for _ in range(len(groups[t])//2*(K//R**r))]
            pattern_mean = {t:np.mean(v) for t,v in groups.items()}
            pattern_var = {t:np.var(v) for t,v in groups.items()}
            def cond(t):
                return beta*m*(equal(t)-r*(r-1)/(2*R))
            for t in order:
                self.assertAlmostEqual(pattern_mean[t],cond(t))
            sums = Counter()
            for shift in range(K):
                pat = tuple(slots[(j*K+shift)//m] for j in range(m))
                sums[pat] += 1
            # 所有位置排序的精确权重，逐个物理编号赋值。
            marginal = [Counter() for j in range(m)]
            direct = 0.
            for pat,freq in sums.items():
                self.assertAlmostEqual(np.mean([pattern_mean[t] for t in pat]),
                    beta*(sum(map(equal,pat))-m*r*(r-1)/(2*R)))
                for perm in it.permutations(pat):
                    for j,t in enumerate(perm):
                        marginal[j][t] += freq
                    if r==2:
                        brute = [np.mean(vals) for vals in it.product(*(groups[t] for t in perm))]
                        second = np.mean(np.square(brute))
                    else:
                        second = sum(pattern_var[t] for t in perm)/m**2+np.mean([pattern_mean[t] for t in perm])**2
                    direct += freq*second/(K*math.factorial(m))
            for j in range(m):
                prob = Counter()
                for pattern,weight in marginal[j].items():
                    d = len(set(pattern))
                    for assign in it.permutations(range(R),d):
                        prob[tuple(assign[k] for k in pattern)] += weight/(math.factorial(m)*K*math.perm(R,d))
                self.assertEqual(len(prob),R**r)
                np.testing.assert_allclose(list(prob.values()),1/R**r)
            all_values = list(it.chain.from_iterable(groups.values()))
            W = np.var(all_values)/m
            w = -.35*eps[:,:,None]*eps[:,None,:]
            C1 = np.mean((eps*np.array([[.4],[1.4]]))**2)
            theory = (1+C1/r+np.mean(w*w)/math.comb(r,2))/m
            self.assertAlmostEqual(W,theory)
            if r==2:
                self.assertAlmostEqual(W,np.var([np.mean(z) for z in it.product(all_values,repeat=m)]))
            D = moments(R,m,r)
            self.assertAlmostEqual(direct,theory-beta**2*(D["W"]-D["L"]))

    def test_finite(self):
        for r in (2,5):
            v = np.array([1.,8.,3.,4.,10.])
            arr = np.array(list(it.combinations(v,r)))
            self.assertAlmostEqual(arr.mean(1).var(),coefficient(r,5,"N")*arr.var(1,ddof=1).mean())
        self.assertEqual(coefficient(5,5,"N"),0)

    def test_signs(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(9,5))
        y = x+np.arange(9)[None,:,None]*rng.normal(size=(5,9,5))*.1
        f,tau = population(dict(A=x,B=x,C=-x),y)
        self.assertTrue(f["truth"]["A"]>0>f["truth"]["C"])
        self.assertEqual(f["coeff"]["A-B"]["C2"],0.)
        self.assertEqual(f["coeff"]["A-B"]["J"],0.)
        self.assertAlmostEqual(f["coeff"]["G"]["A"]["beta2"],
            np.mean([f["coeff"][key]["A"]["beta"]**2 for key in ("A-B","A-C","B-C")]))

    def test_isolation(self):
        self.assertEqual(list(inspect.signature(score).parameters),"ax bxy v h r c".split())
        a = np.ones((1,3))
        t,info = score(a,a,a[0],np.array([1.75,2.,0.]),2,.5)
        self.assertEqual(info,dict(floor=2,nonpos=1,clip=[2]))
        self.assertTrue((t==1).all())
        with self.assertRaises(ValueError):
            score(a*0,a,a[0],a[0],2,.5)
        with self.assertRaises(ValueError):
            score(a,a*np.nan,a[0],a[0],2,.5)
        rng = np.random.default_rng(1)
        y = rng.normal(size=(5,9,3))
        x = dict(P=rng.normal(size=(9,3)))
        a,group,_ = next(plans(5,9))
        for w,l,n in group:
            v,info = one(x,y,a[:len(w)],[w,l,n],True)
            self.assertEqual(info[2]["D"],info[3]["D"])
            self.assertEqual(v.shape,(4,1,3))

    def test_damage(self):
        rng = np.random.default_rng(0)
        x = dict(P=rng.normal(size=(9,3)))
        y = rng.normal(size=(5,9,3))
        a,g,_ = next(plans(5,9))
        rows = np.concatenate([[0],a]+[u.ravel() for group in g for u in group])[None,:]
        with tempfile.TemporaryDirectory() as d:
            args = (Path(d),dict(bank="test",attrs=["P"],shape=list(y.shape)),"A",rows,1)
            with self.assertRaises(ValueError):
                block(*args)
            block(*args,x,y)
            block(*args)
            with self.assertRaises(ValueError):
                block(args[0],dict(args[1],unit=1),*args[2:])
            next(Path(d).glob("*.npy")).write_bytes(b"x")
            with self.assertRaises(ValueError):
                block(*args)

    def test_gate(self):
        pos,neg,zero = [dict(lower=x,upper=x) for x in (1,-1,0)]
        self.assertEqual(verdict(pos,neg),"retain")
        self.assertEqual(verdict(neg,neg),"stop")
        self.assertEqual(verdict(pos,zero),"insufficient")
        self.assertEqual(verdict(zero,neg),"insufficient")
        self.assertEqual(verdict(None,pos),"incomplete")
        rng = np.random.default_rng(10)
        z = {(c,a):rng.normal(size=(13,3))+2 for c in "AB" for a in "WL"}
        result,_ = gate(z,.4)
        rows = []
        for j in range(13):
            w,l = [sum(sign*np.delete(z[c,a],j,axis=0).var(0).mean() for c,sign in zip("AB",[1,-1])) for a in "WL"]
            rows.append([w,l,w-l,(.4-w+l)**2-(w-l)**2])
        np.testing.assert_allclose(np.std(rows,0)*np.sqrt(12),[v["se"] for v in result.values()])
        with self.assertRaises(ValueError):
            stats(np.ones((2,1)))


if __name__=="__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Tests)
    passed = [t._testMethodName for t in suite]
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise SystemExit(1)
    OUT.mkdir(exist_ok=True)
    confirm(OUT/"tests.json",dict(passed=passed,scripts=scripts()))
