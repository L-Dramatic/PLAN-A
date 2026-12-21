"""合成验收。正式输入与真值均不参与。"""
from itertools import product
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from evaluate029 import write
from freeze029 import CONFIG,OUT,PIN,confirm,plan,scripts,sha
from metrics029 import analysis,gate,interval,truth
from pilot029 import PAIRS,OVERLAP,estimate,forecast,moments,slices
import pilot029
import predict029
from summarize029 import rebuild


def synthetic():
    g = np.random.default_rng(21)
    xs = {i:g.normal(size=(9,6)) for i in "SEP"}
    y = g.normal(size=(9,6))+(g.normal(size=(3,9,1))+.2*g.normal(size=(3,9,6)))*np.arange(1,10)[None,:,None]/4
    rows = np.array([np.r_[b,g.integers(9,size=250),g.integers(3,size=1250)]
                     for b in range(12)],dtype="<i8")
    return xs,y,rows


def sample(xs,y,rows):
    a,u = slices(rows,25,4)
    return {i:x[a[0]] for i,x in xs.items()},y[u[0],a[0,:,None]]


class Pilot(unittest.TestCase):
    def test_population(self):
        xs,y,_ = synthetic()
        mu = y.mean(0)
        d = (mu-mu.mean(0))/mu.std(0)
        eps = (y-mu)/mu.std(0)
        x = xs["P"]
        x = (x-x.mean(0))/x.std(0)
        t = (x*d).mean(0)
        a = (x*d-t*(x*x+d*d)/2).mean(1)
        l = ((x-t*d)*eps).mean(2)
        w = -.5*(t*eps[:,None]*eps[None,:]).mean(3)
        co = [np.mean(a*a),np.mean(l*l),2*np.mean(w*w)]
        u = (y-mu.mean(0))/mu.std(0)
        rows = []
        for ids in product(range(3),repeat=4):
            values = []
            for j,k in PAIRS:
                s,r = ids[j],ids[k]
                v = ((x*(u[s]+u[r])-t*(x*x+u[s]*u[r]))/2).mean(1)
                np.testing.assert_allclose(v,a+(l[s]+l[r])/2+w[s,r],atol=1e-13)
                values.append(v)
            rows.extend(np.stack(values,1))
        v = moments(np.array(rows),len(rows))
        res = forecast(v)
        np.testing.assert_allclose([res[k] for k in ("C0","C1","C2")],co,atol=1e-13)
        for key,m,r in (("Ap",225,2),("B",100,5)):
            self.assertAlmostEqual(res[key],(co[0]+co[1]/r+co[2]/(r*(r-1)))/m)
        self.assertEqual([(OVERLAP==k).sum() for k in range(3)],[6,24,6])

    def test_brute(self):
        xs,y = sample(*synthetic())
        actual = estimate(xs,y)
        v = {i:[] for i in ["S","E","P","S-E","S-P","E-P"]}
        for k in range(5):
            train = [j for j in range(25) if j%5!=k]
            vals = {}
            for i,x in xs.items():
                out = np.zeros((5,6))
                for q in range(6):
                    z = y[train,:,q].mean(1)
                    a = x[train,q]
                    H = np.mean([np.var(y[b,:,q],ddof=1) for b in train])
                    A,B,V = np.cov(a,z).flat[[0,1,3]]
                    D = max(V-H/4,V/4)
                    t = min(1,max(-1,B/np.sqrt(A*D)))
                    for j,b in enumerate(range(k,25,5)):
                        u = (y[b,:,q]-z.mean())/np.sqrt(D)
                        h = (x[b,q]-a.mean())/np.sqrt(A)
                        for n,(s,r) in enumerate(PAIRS):
                            out[j,n] += (h*(u[s]+u[r])-t*(h*h+u[s]*u[r]))/12
                vals[i] = out
            for i in v:
                x = vals[i] if len(i)==1 else vals[i[0]]-vals[i[-1]]
                cov = np.cov(x.T)
                groups = [[],[],[]]
                for j,p in enumerate(PAIRS):
                    for h,r in enumerate(PAIRS):
                        groups[len(set(p)&set(r))].append(cov[j,h])
                v[i].append(list(map(np.mean,groups)))
        for i in v:
            np.testing.assert_allclose(np.mean(v[i],0),[actual["rows"][i]["v"+str(k)] for k in range(3)])

    def test_floor_clip(self):
        xs,y = sample(*synthetic())
        y[:,:,0] = np.arange(25)[:,None]+np.array([-30,30,-30,30])
        xs["P"][:,0] = np.arange(25)
        actual = estimate(xs,y)
        self.assertTrue(all(r["floor"]>0 and r["clipP"]>0 for r in actual["folds"]))

    def test_fallback_identical(self):
        xs,y = sample(*synthetic())
        xs["E"] = xs["S"]
        t = estimate(xs,y)["rows"]["S-E"]
        self.assertEqual((t["Ap"],t["B"],t["choice"]),(0,0,"B"))
        xs["S"][:,0] = 2
        t = estimate(xs,y)["rows"]
        self.assertEqual((t["G"]["fallback"],t["P"]["fallback"]),(1,0))
        y[:,:,0] = 1
        self.assertEqual(estimate(xs,y)["rows"]["P"]["reason"],"zeroV")
        y[1,1,0] = np.nan
        with self.assertRaises(ValueError):
            estimate(xs,y)

    def test_thresholds(self):
        self.assertLess(forecast([-1,0,2])["C0"],0)
        self.assertLess(forecast([-1,0,2])["B"],0)
        self.assertEqual(forecast([0,0,0])["choice"],"B")
        self.assertEqual(interval(np.zeros(6))["sign"],"uncertain")
        self.assertEqual(gate(["negative","uncertain"]),"insufficient")
        self.assertEqual(gate(["positive","negative"]),"stop")

    def test_reuse_and_isolation(self):
        self.assertEqual(sha(plan()),PIN)
        xs,y,rows = synthetic()
        self.assertLess(len(np.unique(rows[0,1:26])),25)
        g = np.random.default_rng(88)
        x = {k:g.normal(size=(250,4)) for k in xs}
        bank = g.normal(size=(5,250,4))
        row = np.r_[0,np.arange(250),np.tile(np.arange(5),250)][None,:]
        def extract(m,r):
            p,t = slices(row,m,r)
            return set(zip(np.repeat(p,r),t.flatten()))
        pilot = extract(25,4)
        ap,b,a = extract(225,2),extract(100,5),extract(250,2)
        self.assertEqual([len(pilot),len(ap),len(b),len(a),len(ap-pilot),len(b-pilot)],[100,450,500,500,400,400])
        self.assertEqual(ap & pilot,extract(25,2))
        for choice,selected in (("Ap",ap),("B",b)):
            altered = bank.copy()
            for j,k in (a|b)-(pilot|selected):
                altered[k,j] += 99
            self.assertEqual(estimate(*sample(x,bank,row)),estimate(*sample(x,altered,row)))
            p,u = slices(row,*CONFIG[choice])
            def run(y):
                return predict029.one(x,y,p[0],u[0],0,True)[0]
            np.testing.assert_array_equal(run(bank),run(altered))

    def test_end_to_end(self):
        xs,y,rows = synthetic()
        key = dict(lock="test",shape=list(y.shape),unit=1,inputs="mock")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for start in range(0,12,4):
                pilot029.checkpoint(root,key,rows[start:start+4],xs,y)
            with self.assertRaises(ValueError):
                pilot029.collect(root,dict(key,unit=0),rows,4)
            with patch("pilot029.estimate",side_effect=AssertionError):
                pilots,end = pilot029.collect(root,key,rows,4)
            binding = dict(**key,choices=end["chunks"],attrs=list(xs),q=6)
            blocks = {}
            for c in CONFIG:
                for start in range(0,12,4):
                    predict029.checkpoint(root,binding,c,rows[start:start+4],12,xs,y)
                with patch("predict029.one",side_effect=AssertionError):
                    blocks[c] = predict029.collect(root,binding,c,rows,4)[:2]
            with self.assertRaises(ValueError):
                predict029.collect(root,dict(binding,choices="bad"),"B",rows,4)
            tau,info = truth(xs,y)
            result,tables = analysis(blocks,tau,pilots,4)
            self.assertEqual(len(tables["leave_one"]),9)
            with self.assertRaises(ValueError):
                analysis(blocks,tau,pilots[:-1],4)
            a,b = root/"a",root/"b"
            self.assertEqual(write(a,tables),write(b,tables))
            before = {p:p.read_bytes() for p in a.iterdir()}
            checks = rebuild(a,dict(result,target=dict(truth=info)),dict(B=12,Q=6,chunk=4,config=CONFIG))
            self.assertEqual(result["changes"],checks["changes"])
            self.assertEqual(before,{p:p.read_bytes() for p in a.iterdir()})
            with (root/"pred_A_0000.npy").open("ab") as f:
                f.write(b"corrupt")
            with self.assertRaises(ValueError):
                predict029.collect(root,binding,"A",rows,4)


if __name__=="__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Pilot)
    names = [t._testMethodName for t in suite]
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    OUT.mkdir(exist_ok=True,parents=True)
    confirm(OUT/"tests.json",dict(scripts=scripts(),passed=names))
