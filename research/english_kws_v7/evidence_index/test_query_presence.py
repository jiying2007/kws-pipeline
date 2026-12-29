import unittest,importlib.util
import numpy as np
HAS_SCIPY=importlib.util.find_spec("scipy") is not None
if HAS_SCIPY:
 from query_presence import head_forward_batch,features,fit_logistic,predict
@unittest.skipUnless(HAS_SCIPY,"optional scipy research dependency")
class QueryPresenceTests(unittest.TestCase):
 def test_padding_and_chunk(self):
  rng=np.random.default_rng(3);F,H,C=4,3,6
  w={k:rng.normal(size=s).astype(np.float32) for k,s in {'proj.weight':(H,F),'proj.bias':(H,),'gru.weight_ih_l0':(3*H,H),'gru.weight_hh_l0':(3*H,H),'gru.bias_ih_l0':(3*H,),'gru.bias_hh_l0':(3*H,),'out.weight':(C,H),'out.bias':(C,)}.items()}
  a=rng.normal(size=(4,F)).astype(np.float32);b=rng.normal(size=(11,F)).astype(np.float32)
  np.testing.assert_allclose(head_forward_batch(w,[a,b])[0],head_forward_batch(w,[a])[0],atol=1e-6)
 def test_sequence_and_fit(self):
  def logits(ids):
   a=np.full((len(ids),6),-12.);a[np.arange(len(ids)),ids]=0.;return a
  a=features([logits([1,2,3]),logits([2,3]),logits([1,2,4])],(1,),(2,3),(2,4))
  self.assertGreater(a[0,0],a[1,0]);self.assertGreater(a[0,7],a[2,7])
  x=np.tile(a,(8,1));y=np.tile([1,0,0],8);f=fit_logistic(x,y,np.ones(len(y),bool))
  p=predict(f,x);self.assertGreater(p[0],max(p[1:3]))
if __name__=='__main__':unittest.main()
