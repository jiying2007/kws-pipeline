import itertools,unittest,numpy as np
from sequence_attention import alignment,key_features,score_grad,batch_scores,neutral,logsoftmax
class SequenceAttentionTests(unittest.TestCase):
 def test_neutral(self):
  for t in [3,4,6]:
   q=key_features([1,2,1],4);h=np.zeros((t,2));w=np.zeros((2,q.shape[1]));b=np.zeros(2)
   self.assertAlmostEqual(score_grad(h,q,w,b)[0],0)
 def test_brute(self):
  x=logsoftmax(np.random.default_rng(1).normal(size=(4,3)));a=[]
  for p in itertools.product(range(3),repeat=4):
   y=[k for i,k in enumerate(p)if k and (i==0 or p[i-1]!=k)]
   if y==[1,2]:a.append(sum(x[i,k]for i,k in enumerate(p)))
  np.testing.assert_allclose(alignment(x)[0],np.logaddexp.reduce(a))
 def test_grad(self):
  rng=np.random.default_rng(2);H=rng.normal(size=(6,3));Q=key_features([1,2,1],4);W=rng.normal(size=(3,Q.shape[1]))*.1;b=rng.normal(size=3)*.1
  s,g,gb,gh=score_grad(H,Q,W,b);eps=1e-6
  for p,gg,k in [(W,g,(1,3)),(b,gb,(1,)),(H,gh,(2,1))]:
   p[k]+=eps;u=score_grad(H,Q,W,b)[0];p[k]-=2*eps;v=score_grad(H,Q,W,b)[0];p[k]+=eps;self.assertAlmostEqual(gg[k],(u-v)/(2*eps),places=7)
  np.testing.assert_allclose(batch_scores(H[None],Q,W,b),[s])
 def test_batch_repeats(self):
  q=key_features([1,1,2],4);h=np.random.default_rng(3).normal(size=(4,5,2));w=np.ones((2,q.shape[1]))*.2;b=np.ones(2)
  np.testing.assert_allclose(batch_scores(h,q,w,b),[score_grad(x,q,w,b)[0]for x in h])
 def test_ineligible(self):
  q=key_features([1,2,3],4);self.assertIsNone(score_grad(np.zeros((2,2)),q,np.zeros((2,q.shape[1])),np.zeros(2)))
if __name__=='__main__':unittest.main()
