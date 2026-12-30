import ctypes as C,itertools,subprocess,tempfile,unittest
from pathlib import Path
import numpy as np
from ownership import Recent,Persistent,owned_indices
P=Path(__file__).resolve().parent
OLD=None
def brute(p,q,blank,start,end):
 total=0.
 for seq in itertools.product(range(p.shape[1]),repeat=len(p)):
  collapsed=[];hit=False
  for i,x in enumerate(seq):
   if x!=blank and(not i or x!=seq[i-1]):
    collapsed.append(x)
    if start<=i<end and collapsed[-len(q):]==q:hit=True
  if hit:total+=np.prod(p[np.arange(len(p)),seq].astype(float))
 return total
class TestOwned(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  global OLD
  cls.tmp=tempfile.TemporaryDirectory();OLD=Path(cls.tmp.name)/'legacy.so'
  subprocess.run(['gcc','-Wall','-Wextra','-Werror','-std=c11','-O2','-shared','-fPIC',str(P/'ctc_recent_prepared.c'),'-lm','-o',str(OLD)],check=True)
 @classmethod
 def tearDownClass(cls):cls.tmp.cleanup()
 def test_physical(self):
  for center,tail in ((720,880),(200,440)):
   prev=0;allc=[]
   for clk in range(5120,5120*6,5120):
    lo=max(0,clk-35840);c=np.arange(lo+center,clk-tail+1,320);z=c[owned_indices(c,prev,max(0,clk-1280))]
    allc.extend(z.tolist());prev=max(0,clk-1280)
   self.assertTrue(np.all(np.diff(allc)==320))
 def test_exact_persistent(self):
  rng=np.random.default_rng(1294);p=np.ascontiguousarray(rng.dirichlet([1,2,3],size=6),np.float32)
  for opt in ('-O0','-O2'):
   with tempfile.TemporaryDirectory()as d:
    so=Path(d)/'x.so';subprocess.run(['gcc','-Wall','-Wextra','-Werror','-std=c11',opt,'-shared','-fPIC',str(P/'owned_completion.c'),'-lm','-o',str(so)],check=True)
    lib=C.CDLL(str(so))
    for q in ([0,1],[0,0],[1,0,1]):
     o=Persistent(lib,3,2,q);recent=Recent(OLD)
     for start,end in [(0,2),(2,4),(4,6)]:
      a=o.update(p[start:end]);b=recent.mass(recent.prepare(p[:end],2),q,2,end-start);c=brute(p[:end],q,2,start,end)
      self.assertAlmostEqual(a,b,places=10);self.assertAlmostEqual(a,c,places=6)
 def test_repeat_and_invalid(self):
  with tempfile.TemporaryDirectory() as d:
   so=Path(d)/'x.so';subprocess.run(['gcc','-Wall','-Wextra','-Werror','-std=c11','-O2','-shared','-fPIC',str(P/'owned_completion.c'),'-lm','-o',str(so)],check=True)
   lib=C.CDLL(str(so));p=np.eye(3,dtype=np.float32)[[1,2,2,0,1,2]];o=Persistent(lib,3,0,[1,2])
   self.assertEqual(o.update(p[:2]),1)
   self.assertEqual(o.update(p[2:4]),0)
   bad=np.array([[0.,0.,0.]],np.float32)
   with self.assertRaises(ValueError):o.update(bad)
   self.assertEqual(o.update(p[4:]),1)
   o=Persistent(lib,3,0,[1,1]);p=np.eye(3,dtype=np.float32)[[1,1,0,1]]
   self.assertEqual(o.update(p[:2]),0);self.assertEqual(o.update(p[2:]),1)
   a=Recent(OLD);p=a.prepare(np.eye(3,dtype=np.float32),2)
   with self.assertRaises(ValueError):a.mass(p,[2],2,1)
 def test_stale_tail(self):
  p=np.full((4,3),.01,np.float32);p[np.arange(4),[1,2,0,0]]=.98
  r=Recent(OLD);m=r.mass(r.prepare(p,0),[1,2],0,2);self.assertAlmostEqual(m,.00049204,places=8)
 def test_revision_counterexample(self):
  # First block A then B already completed. Revising old A/B in the later window must not mutate committed state.
  p=np.array([[.01,.98,.01],[.01,.01,.98],[.98,.01,.01],[.98,.01,.01]],np.float32);q=[1,2];r=Recent(OLD)
  self.assertLess(r.mass(r.prepare(p,0),q,0,2),.001)
  revised=p.copy();revised[2]=[.01,.98,.01];revised[3]=[.01,.01,.98]
  self.assertGreater(r.mass(r.prepare(revised,0),q,0,2),.9)
if __name__=='__main__':unittest.main()
