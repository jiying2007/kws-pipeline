import unittest
import numpy as np
try:
    import torch
except ImportError:torch=None
if torch is not None:
    from batched_ctc_anchor import batch_anchor_mass
    from ctc_anchor import anchor_mass
@unittest.skipIf(torch is None,'torch required')
class AnchorBatchTests(unittest.TestCase):
    def test_scalar_parity_grad(self):
        torch.manual_seed(190)
        raw=torch.randn(7,3,4,dtype=torch.double,requires_grad=True);lp=raw.log_softmax(-1)
        lengths=torch.tensor([7,5,6]);labels=torch.tensor([[1,1,2],[2,3,0],[3,3,0]]);lens=torch.tensor([3,2,2]);positions=torch.tensor([1,0,1])
        mask=torch.zeros(7,3,dtype=torch.bool);mask[2:5,:]=True
        total,hit=batch_anchor_mass(lp,lengths,labels,lens,positions,mask)
        for i in range(3):
            a,b=anchor_mass(lp[:lengths[i],i].detach().numpy(),labels[i,:lens[i]].tolist(),int(positions[i]),mask[:lengths[i],i].numpy())
            self.assertAlmostEqual(float(total[i]),a,places=10);self.assertAlmostEqual(float(hit[i]),b,places=10)
        self.assertTrue((hit<=total+1e-12).all())
        (total-hit).sum().backward();self.assertTrue(torch.isfinite(raw.grad).all());self.assertTrue((raw.grad[5:,1]==0).all())
    def test_torch_total(self):
        lp=torch.randn(9,2,5,dtype=torch.double).log_softmax(-1);l=torch.tensor([9,7]);labs=torch.tensor([[1,2,1],[3,3,0]]);ll=torch.tensor([3,2]);mask=torch.ones(9,2,dtype=torch.bool)
        a,b=batch_anchor_mass(lp,l,labs,ll,torch.tensor([1,1]),mask)
        orig=-torch.nn.functional.ctc_loss(lp,labs,l,ll,reduction='none')
        torch.testing.assert_close(a,orig);torch.testing.assert_close(a,b)
    def test_invalid(self):
        lp=torch.zeros(3,1,3);labs=torch.tensor([[1]])
        with self.assertRaises(ValueError):batch_anchor_mass(lp,torch.tensor([3]),labs,torch.tensor([1]),torch.tensor([0]),torch.zeros(3,1,dtype=torch.bool))

    def test_repeated_reference_reachability(self):
        labels=torch.tensor([[1,1]]);lens=torch.tensor([2]);position=torch.tensor([1])
        with self.assertRaisesRegex(ValueError,'unreachable reference'):
            batch_anchor_mass(torch.zeros(2,1,3),torch.tensor([2]),labels,lens,position,torch.ones(2,1,dtype=torch.bool))
        lp=torch.zeros(3,1,3).log_softmax(-1)
        with self.assertRaisesRegex(ValueError,'unreachable anchor'):
            batch_anchor_mass(lp,torch.tensor([3]),labels,lens,position,torch.tensor([[True],[False],[False]]))
        a,b=batch_anchor_mass(lp,torch.tensor([3]),labels,lens,position,torch.tensor([[False],[False],[True]]))
        torch.testing.assert_close(a,b)

    def test_exhaustive_single_frame_reachability(self):
        import itertools
        from ctc_anchor import anchor_mass
        tested=0
        for n in range(1,4):
            for lab in itertools.product([1,2],repeat=n):
                for t in range(1,7):
                    lp=torch.full((t,1,3),-np.log(3),dtype=torch.double)
                    for pos in range(n):
                        for k in range(t):
                            mask=torch.zeros(t,1,dtype=torch.bool);mask[k]=True
                            a,b=anchor_mass(lp[:,0,:].numpy(),lab,pos,mask[:,0].numpy())
                            args=(lp,torch.tensor([t]),torch.tensor([lab]),torch.tensor([n]),torch.tensor([pos]),mask)
                            if not np.isfinite(b):
                                with self.assertRaises(ValueError):batch_anchor_mass(*args)
                            else:
                                c,d=batch_anchor_mass(*args)
                                self.assertAlmostEqual(float(c),a,places=10);self.assertAlmostEqual(float(d),b,places=10)
                            tested+=1
        self.assertEqual(tested,714)
