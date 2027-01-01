import unittest,numpy as np
from pilot import place,SLOT,F
from centering import decompose
class T(unittest.TestCase):
 def test_placement(self):
  pre=np.arange(20,dtype=np.int16);post=np.arange(30,dtype=np.int16);a=np.arange(150,dtype=np.int16)+19;b=np.arange(510,dtype=np.int16)+5
  p,s,g=place(pre,a,post,17,29);q,t,h=place(pre,b,post,17,29)
  self.assertEqual(s,t);self.assertEqual(len(p),len(q));np.testing.assert_array_equal(p[slice(*g)],a);np.testing.assert_array_equal(q[slice(*h)],b)
  p[slice(*s)]=0;q[slice(*t)]=0;np.testing.assert_array_equal(p,q)
 def test_no_clip(self):
  with self.assertRaises(ValueError):place(np.zeros(1,np.int16),np.zeros(SLOT,np.int16),np.zeros(1,np.int16),1,1)
 def test_split(self):
  w=[v for fs in F.values()for a in fs for v in a[:2]]
  self.assertEqual(len(w),len(set(w)))
  for split,fs in F.items():
   for i,(_,_,x,y)in enumerate(fs):
    a,b=x.split(),y.split();d=[j for j,(u,v)in enumerate(zip(a,b)) if u!=v]
    self.assertEqual(len(a),len(b));self.assertEqual(len(d),1)
    if split!='TRAIN':self.assertEqual(d[0], [0,1,len(a)-1][i%3])
 def test_centering(self):
  for i in range(1000):
   z=np.random.default_rng(i).normal(size=(2,2));d,b=decompose(z)
   self.assertEqual(z[0,0]>z[0,1] and z[1,0]<z[1,1],d>0 and abs(b)<d/2)
if __name__=='__main__':unittest.main()
