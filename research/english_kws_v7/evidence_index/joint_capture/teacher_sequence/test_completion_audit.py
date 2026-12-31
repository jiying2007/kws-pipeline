import unittest,numpy as np
from audit import runs,events,summary
class AuditTest(unittest.TestCase):
    def test_runs(self):
        self.assertEqual(runs([0,1,1,0,1,2,2,0]),[[1,1,2],[1,4,4],[2,5,6]])
    def test_signed_physical_release(self):
        p=np.eye(3)[[0,1,1,2,2,0]]
        self.assertEqual(events(p,[1,2],1000),[[-120,40]])
        self.assertEqual(events(p,[2,1],1000),[])
    def test_repeated_blank_split(self):
        p=np.eye(2)[[1,0,1,1,0,1]]
        self.assertEqual(events(p,[1,1],400),[[320,480],[800,800]])
    def test_unique_vs_occurrence(self):
        rows=[dict(events=[[-160,0]],foil=[]),dict(events=[[-320,-160],[0,160]],foil=[]),dict(events=[[0,0]],foil=[[0,0]])]
        s=summary(rows)
        self.assertEqual((s['unique'],s['duplicate'],s['foil'],s['unique_early'],s['first']['n']),(1,1,1,1,4))
if __name__=='__main__':unittest.main()
