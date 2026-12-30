import unittest
from local_alignment import unique_exact
class TestAlignment(unittest.TestCase):
 def test_exact(self):self.assertEqual(unique_exact('abc','abc'),({0:0,1:1,2:2},0))
 def test_sub(self):self.assertEqual(unique_exact('abc','axc'),({0:0,2:2},1))
 def test_ambiguous_repeat(self):self.assertEqual(unique_exact('aa','a'),({},1))
 def test_insert_repeat(self):self.assertEqual(unique_exact('ab','aab'),({1:2},1))
 def test_empty(self):self.assertEqual(unique_exact('ab',''),({},2))
 def test_exhaustive_optimal_paths(self):
  import itertools
  from functools import lru_cache
  @lru_cache(None)
  def enumerate_paths(a,b):
   if not a:return len(b),[()]
   if not b:return len(a),[tuple(None for _ in a)]
   options=[]
   c,p=enumerate_paths(a[1:],b);options.append((c+1,[(None,)+v for v in p]))
   c,p=enumerate_paths(a,b[1:]);options.append((c+1,[tuple(None if x is None else x+1 for x in v)for v in p]))
   c,p=enumerate_paths(a[1:],b[1:]);options.append((c+(a[0]!=b[0]),[(0 if a[0]==b[0]else None,)+tuple(None if x is None else x+1 for x in v)for v in p]))
   best=min(c for c,_ in options);return best,[p for c,ps in options if c==best for p in ps]
  vals=[''.join(x) for n in range(4)for x in itertools.product('ab',repeat=n)]
  for a in vals:
   for b in vals:
    cost,paths=enumerate_paths(a,b);expected={}
    for i in range(len(a)):
     values={p[i]for p in paths}
     if len(values)==1 and None not in values:expected[i]=values.pop()
    self.assertEqual(unique_exact(a,b),(expected,cost),(a,b))
if __name__=='__main__':unittest.main()
