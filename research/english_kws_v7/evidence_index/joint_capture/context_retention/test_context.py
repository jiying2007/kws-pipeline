import json,unittest
from pathlib import Path
P=Path(__file__).resolve().parent
J=lambda p:json.loads(p.read_text())
class ContextTests(unittest.TestCase):
 def test_coverage(self):
  x=J(P/'design.json')
  self.assertEqual(len(x['rows']),128)
  self.assertEqual(len(x['coverage']),8)
  for r in x['coverage']:
   f,c=(r['coverage'][k] for k in ('full','control'))
   self.assertTrue(f['left'] and c['left'] and f['right'] and not c['right'])
   self.assertEqual(f['internal'],f['n'])
   self.assertEqual(c['internal'],c['n']-1)
  held={tuple(x.rstrip('012') for x in r['parts'][r['body_index']])for r in x['rows']if r['split']=='held'}
  self.assertEqual(len(held),4)
  for r in x['rows']:
   if r['split']=='held':continue
   seq=[x.rstrip('012') for x in r['phones']]
   for q in held:self.assertTrue(all(tuple(seq[i:i+len(q)])!=q for i in range(len(seq)-len(q)+1)))
 def test_matched(self):
  x=J(P/'design.json')['rows']; by={}
  for split in ('full','control','onset'):
   by[split]=sorted((r['family']%2,r['source'],r['carrier'],r['role'])for r in x if r['split']==split)
  self.assertEqual(by['full'],by['control']);self.assertEqual(by['onset'],by['control'])
 def test_result(self):
  x=J(P/'aggregate.json')
  self.assertEqual(x['actual_encoder_forwards'],257)
  self.assertEqual(x['actual_updates'],2560)
  self.assertEqual(len(x['arms']),16)
  self.assertEqual(x['coverage']['full'],dict(left=8,internal=28,n=28,right=8))
  self.assertEqual(x['coverage']['control'],dict(left=8,internal=20,n=28,right=0))
  for a in x['arms'].values():
   for cond in ('clean','5dB'):
    self.assertEqual(a['held'][cond]['n'],32)
    self.assertEqual(a['held'][cond]['pairs'],16)
    self.assertEqual(a['transfer'][cond]['n'],48)
    self.assertLessEqual(a['held'][cond]['pair_unique']*2,a['held'][cond]['unique'])
 def test_frozen_transfer(self):
  x=J(P/'aggregate.json')['arms']
  for layer,clean,noise in [('w2v_hidden6',48,32),('w2v_hidden12',44,12)]:
   a=x[layer+'-frozen']
   self.assertEqual(a['transfer']['clean']['unique'],clean)
   self.assertEqual(a['transfer']['5dB']['unique'],noise)
   self.assertAlmostEqual(a['old_train_forward_kl'],0.,places=7)
if __name__=='__main__':unittest.main()
