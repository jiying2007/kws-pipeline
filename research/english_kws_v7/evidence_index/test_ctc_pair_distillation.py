import unittest,importlib.util
HAS_TORCH=importlib.util.find_spec('torch') is not None
if HAS_TORCH:
    import torch
    from ctc_pair_distillation import event_loss
@unittest.skipUnless(HAS_TORCH,'optional torch research dependency')
class PairDistillationTests(unittest.TestCase):
    def test_same_marginals_different_joint(self):
        d=torch.float64;z=torch.tensor([[.36,.24,.24,.16]],dtype=d);y=torch.tensor([[.2,.4,.4,0.]],dtype=d)
        torch.testing.assert_close(event_loss(z,y,[0],'single',.09),event_loss(y,y,[0],'single',.09))
        torch.testing.assert_close(event_loss(z,y,[0],'dual',.09),event_loss(y,y,[0],'dual',.09))
        self.assertGreater(float(event_loss(z,y,[0],'joint',.09)),float(event_loss(y,y,[0],'joint',.09)))
    def test_joint_factorizes_scale(self):
        p=torch.tensor([[.6,.4],[.3,.7]],dtype=torch.float64);q=torch.tensor([[.2,.8],[.8,.2]],dtype=torch.float64)
        def joint(t):
            a,b=t[:,0],t[:,1]
            return torch.stack(((1-a)*(1-b),a*(1-b),(1-a)*b,a*b),1)
        a,b=joint(p),joint(q)
        torch.testing.assert_close(event_loss(a,b,[0,1],'joint',.09),event_loss(a,b,[0,1],'dual',.09))
    def test_invalid_and_zero_support(self):
        a=torch.tensor([[.2,.4,.4,0.]],dtype=torch.float64);b=torch.tensor([[.36,.24,.24,.16]],dtype=torch.float64)
        with self.assertRaises(ValueError):event_loss(a,b,[0],'joint',.09)
        with self.assertRaises(ValueError):event_loss(b,b,[2],'dual',.09)
        with self.assertRaises(ValueError):event_loss(b,b,[0],'bad',.09)
        self.assertTrue(torch.isfinite(event_loss(a,a,[1],'joint',.09)))
if __name__=='__main__':unittest.main()
