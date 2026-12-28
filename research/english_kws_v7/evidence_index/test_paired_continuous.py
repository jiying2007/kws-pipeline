import unittest
import numpy as np
from paired_continuous import *
class PairedContinuousTests(unittest.TestCase):
    def test_full_includes_negative_segments(self):
        spans=[dict(start=0,clipend=10,end=12,source_id=1,role=0),dict(start=12,clipend=20,end=24,source_id=2,role=-1)]
        rows={1:dict(partition='dev',hubert_paths=[[1,2]]),2:dict(partition='dev',hubert_paths=[[2,3]])}
        self.assertEqual(full_path(spans,rows),[1,2,2,3])
        rows[2]['partition']='held'
        with self.assertRaises(ValueError):full_path(spans,rows)
    def test_same_layout_different_families(self):
        a,h=fixed_layout_schedule(2,96,1070);b,j=fixed_layout_schedule(32,96,1070)
        self.assertEqual(h,j);np.testing.assert_equal(a%4,b%4)
        self.assertEqual(a.size,192);self.assertTrue(np.all(b<32*4))
    def test_match(self):
        q=dict(key=['a','voice','A',1,'dev'],layout='mixed',blocks=[[1],[2]],full_path=[1,2],pcm_sha='a')
        r=dict(q,key=['b','voice','A',1,'dev'],pcm_sha='b')
        self.assertEqual(len(match_flows([q],[r])),1)
        for bad in (dict(r,pcm_sha='a'),dict(r,full_path=[2,1]),dict(r,layout='negative')):
            with self.assertRaises(ValueError):match_flows([q],[bad])
if __name__=='__main__':unittest.main()
