import sys,unittest,math
from pathlib import Path
import numpy as np
from segmentation import enumerate_paths,aggregate,whole_spans,complete_in_window
from fast import mass
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'v1330_tdt_prefix'))
from lattice import exact_mass,logsoftmax
class Test(unittest.TestCase):
 def test_all_paths_and_ties(self):
  tokens={0:'▁c',1:'h',2:'oke',3:'▁ch',4:'o',5:'ke',6:'<blk>'}
  p=enumerate_paths('choke',tokens,6);self.assertEqual(p,((3,2),(0,1,2),(3,4,5),(0,1,4,5)))
  out=aggregate(p,[math.log(x)for x in (.1,.08,.02,.01)]);self.assertAlmostEqual(math.exp(out['all_sum']),.21);self.assertAlmostEqual(math.exp(out['all_max']),.1)
 def test_max_vs_sum(self):
  a,b=[math.log(x)for x in (.105,.094)],[math.log(x)for x in (.140,.053)]
  self.assertLess(max(a),max(b));self.assertGreater(aggregate([(1,),(2,)],a)['all_sum'],aggregate([(3,),(4,)],b)['all_sum'])
 def test_word_end(self):
  tok={1:'▁ch',2:'o',3:'ke',4:'d',5:'▁now',6:'▁choke'}
  ids=[1,2,3,4,5];f=list(range(5));d=[1]*5
  s=whole_spans(ids,f,d,tok);self.assertFalse(complete_in_window(s,f,0,3,'choke'));self.assertFalse(complete_in_window(s,f,0,4,'choke'))
  ids=[6,5];f=[0,1];s=whole_spans(ids,f,[1,1],tok);self.assertTrue(complete_in_window(s,f,0,1,'choke'))
  s=whole_spans([6],[0],[1],tok,False);self.assertFalse(complete_in_window(s,[0],0,1,'choke'))
  s=whole_spans([2,3,5],[0,1,2],[1,1,1],tok);self.assertFalse(complete_in_window(s,[0,1,2],0,2,'oke'))
 def test_c_parity(self):
  rng=np.random.default_rng(1332)
  for T in range(1,9):
   for U in range(1,7):
    for j in range(12):
     tl=logsoftmax(rng.normal(size=(T,U,7)));dl=logsoftmax(rng.normal(size=(T,U,5)));path=rng.integers(0,6,U-1).tolist();lab=np.zeros((T,U))
     for u,k in enumerate(path):lab[:,u]=tl[:,u,k]
     a=mass(tl[:,:,6],lab,dl);b=exact_mass(tl,dl,path,6,tuple(range(5)));self.assertAlmostEqual(a,b,places=10)
if __name__=='__main__':unittest.main()
