import itertools,unittest,importlib.util
import numpy as np
HAS_TORCH=importlib.util.find_spec('torch') is not None
if HAS_TORCH:
    import torch
    from ctc_recent_pair_torch import recent_partition,event_nll
    from ctc_recent_torch import recent_mass
def enumerate_paths(x,a,b,last):
    p=x.softmax(-1);T,C=p.shape;out=[torch.zeros((),dtype=p.dtype)for _ in range(4)]
    for seq in itertools.product(range(C),repeat=T):
        tokens=[];flag=0
        for t,k in enumerate(seq):
            if k and (t==0 or k!=seq[t-1]):
                tokens.append(k)
                if t>=T-last:
                    if tokens[-len(a):]==list(a):flag|=1
                    if tokens[-len(b):]==list(b):flag|=2
        out[flag]=out[flag]+p[torch.arange(T),torch.tensor(seq)].prod()
    return torch.stack(out)
@unittest.skipUnless(HAS_TORCH,'optional torch research dependency')
class RecentPairTests(unittest.TestCase):
    def test_exact_gradient(self):
        x=torch.tensor([[.23,.91,-.40],[.60,.12,-.25],[.08,.20,.76]],dtype=torch.float64,requires_grad=True)
        got=recent_partition(x[None],[3],[([1],[2])],2)[0]
        want=enumerate_paths(x,[1],[2],2)
        torch.testing.assert_close(got,want,atol=1e-13,rtol=1e-13)
        torch.testing.assert_close(got,torch.tensor([.2304668274,.2116346115,.4455853513,.1123132098],dtype=x.dtype),atol=1e-9,rtol=0)
        loss=event_nll(got[None],[[False,True,False,True]])[0]
        a=torch.autograd.grad(loss,x,retain_graph=True)[0];b=torch.autograd.grad(-(want[1]+want[3]).log(),x)[0]
        torch.testing.assert_close(a,b,atol=1e-12,rtol=1e-12)
    def test_varied_batch_marginals_padding(self):
        torch.manual_seed(4);x=torch.randn(3,5,5,dtype=torch.float64,requires_grad=True);pairs=[([1,2],[2,1]),([1,1],[1]),([1,2],[1,2])];lengths=[5,4,3]
        for last in (1,2,5):
            y=recent_partition(x,lengths,pairs,last)
            for i,(a,b) in enumerate(pairs):
                want=enumerate_paths(x[i,:lengths[i]],a,b,last)
                torch.testing.assert_close(y[i],want,atol=1e-11,rtol=1e-11)
            for q,m in [(0,y[:,1]+y[:,3]),(1,y[:,2]+y[:,3])]:
                torch.testing.assert_close(m,recent_mass(x,lengths,[p[q]for p in pairs],last),atol=1e-11,rtol=1e-11)
            torch.testing.assert_close(y.sum(1),torch.ones(3,dtype=y.dtype))
        g=torch.autograd.grad(y[2,0],x)[0];self.assertTrue((g[2,3:]==0).all())
    def test_cutoff_repeat_and_overlap(self):
        # early A not made recent by B; a repeat held across cutoff is not a new A.
        def case(seq,a,b,last,want):
            x=torch.full((1,len(seq),4),-50.,dtype=torch.float64);x[0,range(len(seq)),seq]=0
            y=recent_partition(x,[len(seq)],[(a,b)],last)[0];self.assertEqual(int(y.argmax()),want);self.assertGreater(float(y[want]),1-1e-12)
        case([1,1,2],[1],[2],2,2)
        case([1,0,1,2],[1],[2],2,3)
        case([1,2],[1,2],[2],1,3)
        case([1,1],[1],[2],1,0)
        case([1,0,1],[1,1],[2],1,1)
    def test_joint_not_marginal_and_partial_labels(self):
        f=lambda p:torch.tensor(p,dtype=torch.float64).log().clamp_min(-750)
        a=recent_partition(f([[[.2,.4,.4]]]),[1],[([1],[2])],1)
        b=recent_partition(f([[[.6,.4,0],[.6,0,.4]]]),[2],[([1],[2])],2)
        torch.testing.assert_close(a[0],torch.tensor([.2,.4,.4,0.],dtype=a.dtype))
        torch.testing.assert_close(b[0],torch.tensor([.36,.24,.24,.16],dtype=b.dtype))
        for allow in ([[False,True,False,True]],[[True,False,True,False]],[[True,True,True,True]]):
            torch.testing.assert_close(event_nll(a,allow),event_nll(b,allow))
        self.assertNotEqual(float(event_nll(a,[[False,True,False,False]])),float(event_nll(b,[[False,True,False,False]])))
        with self.assertRaises(ValueError):event_nll(a,[[False,False,False,False]])
    def test_tiny_and_invalid(self):
        x=torch.tensor([[[0.,-100.,-120.],[0.,-100.,-120.]]],dtype=torch.float64,requires_grad=True)
        y=recent_partition(x,[2],[([1],[2])],2)
        self.assertTrue((y>0).all());loss=event_nll(y,[[False,False,False,True]]);self.assertTrue(torch.isfinite(torch.autograd.grad(loss,x)[0]).all())
        with self.assertRaises(ValueError):recent_partition(x,[3],[([1],[2])],2)
        with self.assertRaises(ValueError):recent_partition(x,[2],[([0],[2])],2)
if __name__=='__main__':unittest.main()
