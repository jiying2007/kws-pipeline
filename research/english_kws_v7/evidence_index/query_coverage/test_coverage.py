import unittest,json
from pathlib import Path
from coverage_select import norm,grams,coverage,PHONES
P=Path(__file__).resolve().parent
class T(unittest.TestCase):
 def test_pre_render_contract(self):
  d=json.loads((P/'selection.json').read_text());tr=d['train'];u=[coverage(tr,n)for n in (1,2,3)]
  self.assertEqual(u[0],{(p,)for p in PHONES});self.assertGreaterEqual(min(d['train_counts'].values()),2)
  words=set();paths=set()
  for p in tr+[q for v in d['held'].values()for q in v]:
   a,b=map(norm,p['phones']);self.assertEqual(len(a),len(b));self.assertEqual(sum(x!=y for x,y in zip(a,b)),1)
   for w,q in zip(p['words'],(a,b)):
    self.assertNotIn(w,words);self.assertNotIn(q,paths);words.add(w);paths.add(q)
  for s,ps in d['held'].items():
   self.assertEqual(len(ps),12)
   self.assertEqual(len({(r['stratum'],r['position_class'],r['intent'])for r in ps}),12)
   for p in ps:
    for q in map(norm,p['phones']):
     self.assertTrue(grams(q,1)<=u[0]);self.assertTrue(grams(q,2)<=u[1]);self.assertEqual(grams(q,3)<=u[2],p['stratum']=='covered_trigram')
 def test_context_contract(self):
  self.assertEqual(grams(('P','AE','T'),2),{('P','AE'),('AE','T')})
  self.assertEqual(grams(('P','AE','T'),3),{('P','AE','T')})
  self.assertEqual(norm(['P','AE1','T']),('P','AE','T'))
if __name__=='__main__':unittest.main()
