import itertools,unittest
try:
    import torch
except ImportError:
    torch=None
if torch is not None:
    from coarse_ctc import project_log_probs,run_nll,collapse_runs
@unittest.skipIf(torch is None,"torch required")
class TestCoarseCTC(unittest.TestCase):
    def test_exhaustive(self):
        torch.manual_seed(177)
        for T in range(1,5):
            p=torch.rand(T,1,3,dtype=torch.float64);p=p/p.sum(-1,keepdim=True)
            for target in ([1],[2],[1,2]):
                if len(target)>T:continue
                expected=0.
                for path in itertools.product(range(3),repeat=T):
                    if collapse_runs([x for x in path if x])==target:
                        expected+=float(torch.tensor([p[t,0,z] for t,z in enumerate(path)]).prod())
                result=run_nll(p.log(),torch.tensor([T]),torch.tensor([target]),torch.tensor([len(target)]))
                self.assertAlmostEqual(float((-result).exp()),expected,places=11)
    def test_project_and_grad(self):
        raw=torch.randn(5,2,4,dtype=torch.double,requires_grad=True);lp=project_log_probs(raw.log_softmax(-1),[0,1,1,2],3);torch.testing.assert_close(lp.exp().sum(-1),torch.ones(5,2,dtype=torch.double))
        v=run_nll(lp,torch.tensor([5,3]),torch.tensor([[1,2],[2,0]]),torch.tensor([2,1]));v.sum().backward();self.assertTrue(torch.isfinite(raw.grad).all());self.assertTrue((raw.grad[3:,1]==0).all())
    def test_blank_separated_repetition(self):
        p=torch.log(torch.tensor([[[.01,.99]],[[.99,.01]],[[.01,.99]]],dtype=torch.double))
        x=run_nll(p,torch.tensor([3]),torch.tensor([[1]]),torch.tensor([1]))
        self.assertAlmostEqual(float((-x).exp()),1-.01*.99*.01,places=9)
        with self.assertRaises(ValueError):run_nll(p,torch.tensor([3]),torch.tensor([[1,1]]),torch.tensor([2]))
