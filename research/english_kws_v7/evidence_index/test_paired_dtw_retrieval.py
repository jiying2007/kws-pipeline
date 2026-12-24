import unittest,numpy as np
from paired_dtw_retrieval import cosine_dtw,retrieval_ranks
class TestDTW(unittest.TestCase):
    def test_identity(self):
        a=np.array([[1.,0.],[0.,1.]])
        self.assertAlmostEqual(cosine_dtw(a,a),0)
        self.assertAlmostEqual(cosine_dtw(a,np.repeat(a,2,axis=0)),0)
    def test_order(self):
        a=np.array([[1.,0.],[0.,1.]])
        self.assertGreater(cosine_dtw(a,a[::-1]),0)
        self.assertAlmostEqual(cosine_dtw(a,a[::-1]),cosine_dtw(a[::-1],a))
    def test_rank(self):
        self.assertEqual(retrieval_ranks([[0,1],[2,2]]),[1,2])
    def test_invalid(self):
        for a,b in [(np.zeros((1,2)),np.ones((1,2))),(np.ones((1,2)),np.ones((1,3)))]:
            with self.assertRaises(ValueError):cosine_dtw(a,b)
        with self.assertRaises(ValueError):retrieval_ranks([[0,1]])
if __name__=='__main__':unittest.main()
