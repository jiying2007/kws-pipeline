import unittest,itertools,math
import numpy as np
from ordered_segment_graph import ordered_intervals,interval_backward,graph_partition,graph_loss,causal_emit
class TestOrderedSegmentGraph(unittest.TestCase):
    def test_interval_exhaustive_and_gradient(self):
        rng=np.random.default_rng(899);x=rng.normal(size=(5,2));v,c=ordered_intervals(x,5)
        for end in range(5):
            for a in range(1,end+1):
                span=x[end-a:end+1];scores=[sum(span[t,int(t>=k)]for t in range(a+1))for k in range(1,a+1)]
                self.assertAlmostEqual(v[end,a],(np.logaddexp.reduce(scores)-math.log(a))/(a+1))
                self.assertAlmostEqual(c['best'][end,a],max(scores));self.assertAlmostEqual(c['log_count'][a],math.log(a))
        g=np.where(np.isfinite(v),rng.normal(size=v.shape),0);dx=interval_backward(g,c);fd=[]
        def obj(x):q=ordered_intervals(x,5)[0];return float(np.sum(q[np.isfinite(q)]*g[np.isfinite(q)]))
        for i in range(x.size):
            e=np.eye(x.size)[i].reshape(x.shape)*1e-5;fd.append((obj(x+e)-obj(x-e))/2e-5)
        np.testing.assert_allclose(dx,np.array(fd).reshape(x.shape),atol=1e-8)
    def test_graph_exhaustive(self):
        z=np.full((4,3,2),-np.inf);rng=np.random.default_rng(12)
        for t in range(4):z[t,:min(3,t+1)]=rng.normal(size=(min(3,t+1),2))
        def enum(s=0):
            if s==len(z):return [(0.,[])]
            out=enum(s+1)
            for t in range(s,min(len(z),s+3)):
                for r in range(2):
                    for a,path in enum(t+1):
                        out.append((a+z[t,t-s,r],[(s,t,r)]+path))
            return out
        paths=enum()
        for req in (None,[],[(0,[1]),(1,[3])]):
            v=[(s,p)for s,p in paths if req is None or (len(req)==len(p)and all(r==e[0]and t in e[1]for (_,t,r),e in zip(p,req)))]
            a,g=graph_partition(z,req);b=np.logaddexp.reduce([s for s,p in v]);self.assertAlmostEqual(a,b)
            h=np.zeros_like(z)
            for s,p in v:
                for start,end,r in p:h[end,end-start,r]+=np.exp(s-b)
            np.testing.assert_allclose(g,h,atol=1e-10)
        _,g=graph_loss(z,[(0,[1]),(1,[3])]);i=(3,1,1);a=z.copy();b=z.copy();a[i]+=1e-5;b[i]-=1e-5
        self.assertAlmostEqual(g[i],(graph_loss(a,[(0,[1]),(1,[3])])[0]-graph_loss(b,[(0,[1]),(1,[3])])[0])/2e-5,places=8)
    def test_no_prefix_reuse_or_path_count(self):
        z=np.full((4,4,1),-np.inf);z[1,1,0]=1;z[3,3,0]=2
        self.assertEqual(len(causal_emit(z)),1)
        with self.assertRaises(ValueError):graph_partition(z,[(0,[1]),(0,[3])])
        z[3,1,0]=.8
        self.assertEqual(len(causal_emit(z)),2);self.assertAlmostEqual(graph_partition(z,[(0,[1]),(0,[3])])[0],1.8)
        weak=np.full((5,3),-.5);v,c=ordered_intervals(weak,5)
        self.assertAlmostEqual(c['log_count'][4],math.log(6));self.assertAlmostEqual(v[4,4],-.5)
        self.assertLess(v[4,4],.8)
        with self.assertRaises(ValueError):graph_partition(z,[(0,[1,2]),(0,[2,3])])

    def test_symbolic_repeat_and_blank(self):
        one=np.array([[3,-6],[-6,3],[-6,-6],[-6,3]],float)
        two=np.array([[3,-6],[-6,3],[3,-6],[-6,3]],float)
        def run(x):return causal_emit(ordered_intervals(x,4)[0][:,:,None])
        self.assertEqual([(a,b)for a,b,_,_ in run(one)],[(0,1)])
        self.assertEqual([(a,b)for a,b,_,_ in run(two)],[(0,1),(2,3)])
        self.assertEqual(run(np.full((4,2),-1.)),[])
        weak=np.full((5,3),-.1);v,c=ordered_intervals(weak,5)
        self.assertAlmostEqual(c['raw'][4,4],math.log(6)-.5)
        self.assertGreater(c['raw'][4,4],.8)
        self.assertLess(v[4,4],.4)
