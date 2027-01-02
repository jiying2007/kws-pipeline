import unittest,json,collections
from pathlib import Path
from eval_context import edits
class Test(unittest.TestCase):
 def test_edit_attribution(self):
  self.assertEqual(edits((1,2,3),(1,5,3),1,2),{'body_sub':1})
  self.assertEqual(edits((1,2,3),(1,2,4),1,2),{'carrier_sub':1})
  self.assertEqual(edits((1,2,3),(1,4,2,3),1,2),{'ambiguous_ins':1})
  self.assertEqual(edits((1,2,3),(1,3),1,2),{'body_del':1})
 def test_context_freeze(self):
  d=json.loads(Path('selection.json').read_text());seen=set();paths=set();templates=collections.defaultdict(set)
  for r in d['families']:
   self.assertFalse(seen.intersection(r['words']));seen.update(r['words'])
   for q in r['phones']:
    q=tuple(x.rstrip('012')for x in q);self.assertNotIn(q,paths);paths.add(q)
   self.assertEqual(len(r['contexts']),2)
   for t in r['contexts']:
    key=(t['pre'],t['post']);templates[r['split']].add(key)
    self.assertEqual(r['phrase_pos'],'initial' if not t['pre']else 'final'if not t['post']else 'medial')
  self.assertFalse(templates['TRAIN']&templates['CAL']);self.assertFalse(templates['TRAIN']&templates['LOCKED'])
  # CAL/LOCKED share exact context templates; clearly not independently held from each other.
  self.assertEqual(templates['CAL'],templates['LOCKED'])
  for s,n in [('TRAIN',8),('CAL',4),('LOCKED',4)]:
   self.assertEqual(collections.Counter(r['phrase_pos']for r in d['families']if r['split']==s),dict(initial=n,medial=n,final=n))
if __name__=='__main__':unittest.main()
