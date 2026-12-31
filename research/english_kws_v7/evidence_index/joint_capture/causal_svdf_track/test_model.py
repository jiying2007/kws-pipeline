import unittest,torch,numpy as np
from model import SVDFTrack,assignment_loss
from feature_core import controls
class T(unittest.TestCase):
 def test_causal(self):
  torch.set_num_threads(1);torch.manual_seed(1315);m=SVDFTrack().eval();x=torch.randn(2,128,128)
  with torch.no_grad():
   a=m(x)[0];b=m(x[:,:70])[0];y=x.clone();y[:,70:]=x[:,70:]*100;c=m(y)[0]
  torch.testing.assert_close(a[:,:,:70],b);torch.testing.assert_close(a[:,:,:70],c[:,:,:70])
 def test_assignment(self):
  z=torch.tensor([[[1.,4.],[3.,2.]],[[3.,1.],[2.,5.]]]);loss,sw=assignment_loss(z);self.assertEqual(sw.tolist(),[False,True]);self.assertEqual(loss.item(),1.5)
 def test_controls(self):
  x=np.ones((4,128),np.float32);a=np.zeros((4,32),np.float32);self.assertTrue(np.array_equal(controls(x,a,'dual'),x));self.assertTrue(np.array_equal(controls(x,a,'avg'),np.zeros_like(x)));self.assertTrue(np.array_equal(controls(x,a,'raw')[:,64:],np.zeros((4,64))));np.testing.assert_array_equal(controls(x,a,'power')[:,:64],x[:,:64]);np.testing.assert_array_equal(controls(x,a,'power')[:,64:],0)
if __name__=='__main__':unittest.main()
