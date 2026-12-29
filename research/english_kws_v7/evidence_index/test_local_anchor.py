import unittest
import numpy as np
from local_anchor import viterbi,peak,check_peak,segment_tokens
class TestLocalAnchor(unittest.TestCase):
    def test_repeat_requires_blank(self):
        z=np.log(np.array([[.1,.8,.1],[.8,.1,.1],[.1,.8,.1],[.1,.1,.8]]));p=viterbi(z,[1,1,2])
        self.assertEqual([x.tolist()for x in p],[[0],[2],[3]])
        self.assertIsNone(viterbi(z[:2],[1,1,2]))
    def test_prefix_confidence_and_path(self):
        z=np.log(np.array([[.1,.8,.1],[.2,.4,.4]]));q=peak(z,[0,1],1);self.assertEqual(q['tick'],0);self.assertTrue(check_peak(z,q));self.assertFalse(check_peak(z[:,::-1],q) if q['tick']>=len(z) else check_peak(np.log(np.array([[.8,.1,.1]])),q))
        self.assertEqual(segment_tokens([1,2,3],[[[1],[4]],[[2,3],[5]]]),[[0],[1,2]])
        self.assertIsNone(segment_tokens([1,9],[[[1]],[[2]]]))
if __name__=='__main__':unittest.main()
