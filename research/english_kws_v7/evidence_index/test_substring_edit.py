import unittest,itertools
from substring_edit import substring_edit
def lev(a,b):
 d=list(range(len(b)+1))
 for i,x in enumerate(a,1):
  t=[i]
  for j,y in enumerate(b,1):t.append(min(d[j]+1,t[-1]+1,d[j-1]+(x!=y)))
  d=t
 return d[-1]
class TestSubstringEdit(unittest.TestCase):
 def test_exact_and_partial(self):
  self.assertEqual(substring_edit([2,3],[9,2,3,8]),(0,1,3))
  self.assertEqual(substring_edit([2,3],[9,2,8])[0],1)
  self.assertEqual(substring_edit([2,3],[])[0],2)
 def test_exhaustive(self):
  for q in itertools.product(range(2),repeat=3):
   for o in itertools.product(range(2),repeat=5):
    c,s,e=substring_edit(q,o);self.assertEqual(c,min(lev(q,o[i:j])for i in range(len(o)+1)for j in range(i,len(o)+1)));self.assertEqual(lev(q,o[s:e]),c)
 def test_empty(self):
  with self.assertRaises(ValueError):substring_edit([],[])
if __name__=='__main__':unittest.main()
