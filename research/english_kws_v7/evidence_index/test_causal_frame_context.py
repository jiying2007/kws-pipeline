import unittest
import torch
from causal_frame_context import causal_mean,MeanReadout,ResidualDepthwiseReadout
class CausalContext(unittest.TestCase):
    def test_mean(self):
        x=torch.tensor([[[3.],[6.],[9.],[12.]]]);torch.testing.assert_close(causal_mean(x),torch.tensor([[[3.],[4.],[6.],[9.]]]))
    def test_prefix(self):
        torch.manual_seed(8);x=torch.randn(2,11,4);y=x.clone();y[:,5:]=100.
        for m in (MeanReadout(4,3),ResidualDepthwiseReadout(4,3)):
            if hasattr(m,'conv'):torch.nn.init.normal_(m.conv.weight)
            torch.testing.assert_close(m(x)[:,:5],m(y)[:,:5],rtol=0,atol=0)
    def test_residual_zero(self):
        m=ResidualDepthwiseReadout(4,3);x=torch.randn(2,5,4)
        torch.testing.assert_close(m(x),m.linear(x),atol=0,rtol=0)
        m(x).sum().backward();self.assertTrue(torch.isfinite(m.conv.weight.grad).all())
    def test_invalid(self):
        with self.assertRaises(ValueError):causal_mean(torch.zeros(1,0,3))
        with self.assertRaises(ValueError):causal_mean(torch.zeros(1,2,3),0)
        with self.assertRaises(ValueError):ResidualDepthwiseReadout(4,3,0)
if __name__=='__main__':unittest.main()
