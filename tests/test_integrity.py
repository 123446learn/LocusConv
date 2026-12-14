"""Small offline tests, including corrupt input and changed output controls."""
import contextlib, hashlib, io, json, os, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'revision'))
import check,predict
from count_graph import Design, rectangular, incidence

class Tests(unittest.TestCase):
    def test_checksum_rejects_changed_bytes(self):
        with tempfile.TemporaryDirectory() as d,patch.object(check,'ROOT',Path(d)):
            p=Path(d)
            (p/'x.csv').write_bytes(b'a,b\n1,2\n')
            check.store(p/'SHA256.json',{'x.csv':check.sha(p/'x.csv')})
            self.assertEqual(check.verify()['verified_files'],1)
            (p/'x.csv').write_bytes(b'a,b\n1,3\n')
            with self.assertRaises(ValueError):check.verify()

    def test_input_support(self):
        z=predict.load_arrays(ROOT/'demo/H9_chr21.npz')
        self.assertGreater(np.sum(~z['av']),0)
        predict.validate(z)
        z['pp'][0,1]=z['pp'][0,0]
        with self.assertRaises(ValueError):predict.validate(z)

    def test_changed_or_invalid_scores(self):
        x=predict.load_arrays(ROOT/'demo/RPE_chr22_expected.npz')
        self.assertEqual(predict.compare(x,x)['mean3']['outside_tolerance'],0)
        for v in [1e5,np.inf,np.nan,-1.]:
            changed={k:q.copy() for k,q in x.items()}
            changed['s17'][0]=v
            with self.assertRaises((AssertionError,ValueError)):predict.compare(changed,x)

    def test_normalization_shift(self):
        a=rectangular(2,2)
        y=np.array([3.,7.,9.,1.])
        m=np.array([4.,6.,5.,5.])
        design=Design(a)
        left=design.split(y,m);right=design.split(y,m*np.exp(a@np.array([.2,-.4,.6,-.1])))
        self.assertAlmostEqual(left.terms[0],right.terms[0],places=9)
        self.assertAlmostEqual(left.loss,left.terms.sum(),places=9)
        self.assertGreater(abs(left.loss-right.loss),.1)

    def test_no_pair_direction(self):
        a=incidence([(0,1),(1,2),(2,0)])
        r=Design(a).split(np.array([2.,3.,8.]),np.ones(3))
        self.assertAlmostEqual(r.terms[0],0.,places=10)

    def test_empty_block(self):
        with self.assertRaises(ValueError):Design(rectangular(2,2)).split(np.zeros(4),np.ones(4))

    def test_bad_csv(self):
        with tempfile.TemporaryDirectory() as d:
            x,y=Path(d)/'x.csv',Path(d)/'y.csv'
            x.write_bytes(b'id,x\nX,0.42\n')
            for invalid in (b'id,x\nX,0.43\n',b'id,x\nY,0.42\n',b'id,x\nX,nan\n'):
                y.write_bytes(invalid)
                with self.assertRaises(AssertionError):check.compare_csv(x,y)

if __name__=='__main__':unittest.main(verbosity=2)
