import unittest,numpy as np
from cues import features,anchors,labels
from events import event_score
class Cues(unittest.TestCase):
 def test_suffix_causal(self):
  r=np.random.default_rng(1);x=r.normal(size=9600)*.03;t,f=features(x)
  a,b=features(x[:6400]);np.testing.assert_array_equal(t[:len(a)],a);np.testing.assert_array_equal(f[:len(a)],b)
  y=x.copy();y[6400:]=100;t2,g=features(y);np.testing.assert_array_equal(f[t<=6400],g[t2<=6400])
 def test_release(self):
  t,f=features(np.zeros(3200));self.assertEqual(t[0],1920);self.assertEqual(t[-1],3200);self.assertEqual(f.shape,(5,54));self.assertTrue(np.isfinite(f).all())
 def test_labels(self):
  t=np.arange(1920,9000,320);r=np.ones(len(t));c=dict(frication=None,release=None)
  y,w=labels(t,[4000,4400],c,1,r,'wave')
  self.assertTrue(np.all(w[y==1]==.5));self.assertTrue(set(y).issubset({1,2}))
 def test_episode(self):
  t=np.arange(1920,1920+6*320,320);p=np.array([[.9,.01,.05,.04],[.01,.9,.05,.04]]+[[0,0,1,0]]*4)
  q=event_score(p,t,.5,dict(span=[960,960],role=0));self.assertEqual(len(q['events']),1);self.assertEqual(q['false'],0)
 def test_cues_absence(self):
  d=anchors(np.zeros(9600),4800);self.assertIsNone(d['release']);self.assertIsNone(d['frication'])
if __name__=='__main__':unittest.main()
