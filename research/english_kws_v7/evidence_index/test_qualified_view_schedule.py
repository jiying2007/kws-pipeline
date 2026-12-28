import unittest
from qualified_view_schedule import make_schedule
class TestQualifiedViewSchedule(unittest.TestCase):
    def test_no_unqualified_views(self):
        g=[1,2,3];views=['a','b','c','d'];q={'a':set(g),'b':set(g),'c':{1,3},'d':{2,3}};s,p=make_schedule(g,views,q,['a','b'],20)
        for ix,pairs in zip(s,p):
            self.assertNotEqual(ix[0],ix[1])
            for g0,pp in zip(ix,pairs):
                self.assertNotEqual(set(pp),{'a','b'});self.assertTrue(all(g[g0]in q[v]for v in pp))
        t,r=make_schedule(g,views,q,['a','b'],20);self.assertEqual(s.tolist(),t.tolist());self.assertEqual(p,r)
    def test_reject_no_extra_or_old(self):
        with self.assertRaises(ValueError):make_schedule([1,2],['a','b','c'],{'a':{1,2},'b':{1,2},'c':{1}},['a','b'])
if __name__=='__main__':unittest.main()
