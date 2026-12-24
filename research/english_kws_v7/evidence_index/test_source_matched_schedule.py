import unittest
from source_matched_schedule import remap_batches
class SourceScheduleTest(unittest.TestCase):
    def test_source_and_shape(self):
        sources={i:'a' if i<5 else 'b' for i in range(10)}
        b=[[0,1,5,6],[2,3,7],[1,9,4]]*5
        a=remap_batches(b,sources,[0,1,2,5,6,7],seed=27)
        self.assertEqual(a,remap_batches(b,sources,[0,1,2,5,6,7],seed=27))
        for x,y in zip(b,a):
            self.assertEqual([sources[i] for i in x],[sources[i] for i in y])
            self.assertEqual(len(y),len(set(y)))
            self.assertTrue(set(y)<={0,1,2,5,6,7})
        self.assertEqual({i for y in a for i in y},{0,1,2,5,6,7})
    def test_rejection(self):
        with self.assertRaises(ValueError):remap_batches([[0,1]],{0:'a',1:'a'},[0],seed=1)
        with self.assertRaises(ValueError):remap_batches([[0,1]],{0:'a',1:'b'},[0],seed=1)
        with self.assertRaises(ValueError):remap_batches([[0]],{0:'a'},[0,0],seed=1)
if __name__=='__main__':unittest.main()
