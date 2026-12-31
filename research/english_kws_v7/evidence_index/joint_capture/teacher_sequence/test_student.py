import unittest,numpy as np,torch
from student import features,Model,collapse,sequence_matches
class Tests(unittest.TestCase):
 def test_prefix_feature(self):
  x=np.arange(5000,dtype=np.int16);a,t=features(x);b,u=features(x[:3400]);np.testing.assert_array_equal(t[:len(u)],u);np.testing.assert_allclose(a[:len(b)],b,atol=1e-5,rtol=0)
 def test_prefix_model(self):
  torch.manual_seed(7);m=Model(5).eval();x=torch.randn(1,100,40)
  with torch.inference_mode():a=m(x);b=m(x[:,:60]);c=m(torch.cat((x[:,:60],100*x[:,60:]),1))
  torch.testing.assert_close(a[:,:60],b,atol=1e-5,rtol=1e-5);torch.testing.assert_close(a[:,:60],c[:,:60],atol=1e-5,rtol=1e-5)
 def test_collapse_repeat(self):
  p=collapse([0,1,1,0,1,2,2,0]);self.assertEqual(p,[(1,1),(1,4),(2,5)]);self.assertEqual(sequence_matches(p,[1,2]),[5]);self.assertEqual(sequence_matches(p,[1,1]),[4])
 def test_short(self):
  a,t=features(np.zeros(399,np.int16));self.assertEqual(len(a),0)
if __name__=='__main__':unittest.main()
