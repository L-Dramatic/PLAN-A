import unittest, itertools
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from swap import standardized, pair_indices, pair_stats, analyze
from class_offsets import measure, centered
from permute_rows import perm
from capture_dattri import pixel_baseline

class TestSwap(unittest.TestCase):
    def test_common_pairs_without_rematching(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            x=dict(target_id=np.arange(4),train_id=np.arange(4),label=np.ones(4,dtype=int),
                   group=np.arange(4),margin=np.arange(4,dtype=float),explore=np.ones(4,dtype=bool),
                   score=np.eye(4),indices=np.arange(4)[:,None],truth=np.eye(4))
            files={k:root/(k+'.npz') for k in ['a','b']}
            np.savez(files['a'],**x)
            x['score'][:,0]=0
            np.savez(files['b'],**x)
            r,ids=analyze(files,root/'out',1.,return_pair_ids=True)
            self.assertEqual((r['eligible_pairs'],r['joint_pairs']),(2,1))
            self.assertEqual(ids.tolist(),[[2,3]])

    def test_float32_ranks(self):
        x=np.arange(50,dtype=np.float32)[:,None]
        from diagnose_lds import norm_ranks
        p=norm_ranks(x)[0]
        self.assertEqual(p.dtype,np.float64)
        self.assertAlmostEqual(float((p*p).sum()),1.,places=14)

    def test_perfect_and_shared(self):
        y=standardized([[1,1],[2,2],[3,4],[4,3]])
        pairs=np.array([[0,1]])
        r=pair_stats(y,y,pairs)
        self.assertAlmostEqual(r['D'][0],.2)
        self.assertAlmostEqual(r['direction_cos'][0],1)
        z=pair_stats(y,y[:,[0,0]],pairs)
        self.assertAlmostEqual(z['D'][0],0)
        self.assertTrue(np.isnan(z['direction_cos'][0]))
        self.assertAlmostEqual(pair_stats(y,y[:,::-1],pairs)['D'][0],-.2)

    def test_match(self):
        ids=np.array([7,3,2,5,1,6])
        margin=np.array([.4,0,.5,.9,.2,.22])
        label=np.array([1,1,1,1,2,2])
        p=pair_indices(ids,label,margin,.41)
        self.assertEqual(p.tolist(),[[1,0],[2,3],[4,5]])
        self.assertEqual(len(np.unique(p)),6)
        self.assertEqual(pair_indices(ids,label,margin,0.).shape,(0,2))

    def test_pixel(self):
        p=pixel_baseline(np.eye(2),np.array([[1.,2.],[0.,1.]]),np.arange(2),np.arange(2))
        np.testing.assert_allclose(p,np.diag([1/np.sqrt(5.),1.]))

    def test_invariant(self):
        g=np.random.default_rng(75)
        a=g.normal(size=(10,4))
        lab=np.repeat([0,1],5)
        y=np.repeat([0,1],2)
        ix=np.array([[0,1,5,6],[0,4,6,9],[2,4,5,8],[3,4,7,9]])
        r=measure(a,lab,y,ix,g.normal(size=(4,4)),np.array([[0,1],[2,3]]),2)
        self.assertAlmostEqual(r['raw_D'],r['centered_D'])
        self.assertEqual(r['changed_topk'],0)
        np.testing.assert_array_equal(lab[perm(lab,13)],lab)

    def test_order_and_holdout(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            x=dict(target_id=np.arange(4),train_id=np.arange(4),train_label=np.array([7,7,3,3]),
                label=np.array([7,7,3,3]),group=np.arange(4),margin=np.array([0.,.1,.2,.2]),
                explore=np.array([1,1,0,0]),score=np.eye(4),indices=np.array([[0],[1],[2],[3]]),truth=np.eye(4))
            files={k:root/(k+'.npz') for k in ['a','b']}
            for path in files.values(): np.savez(path,**x)
            r=analyze(files,root/'ok',.2)
            self.assertEqual(r['joint_pairs'],1)
            self.assertEqual(r['groups'],2)
            x['train_id']=np.arange(4)[::-1]
            np.savez(files['b'],**x)
            with self.assertRaises(ValueError): analyze(files,root/'fail',.2)
            del x['train_id']
            np.savez(files['b'],**x)
            with self.assertRaises(ValueError): analyze(files,root/'fail2',.2)
