import collections,hashlib,json,unittest
from pathlib import Path
import numpy as np
from remix import bandpower
P=Path(__file__).resolve().parent;C=P.parent/'v1324_context';J=lambda p:json.loads(p.read_text())
class NoiseTests(unittest.TestCase):
 def test_parseval(self):
  for n in (511,512):
   x=np.random.default_rng(n).normal(size=n)
   self.assertAlmostEqual(bandpower(x).sum(),float(np.mean(x*x)),places=12)
 def test_board(self):
  d=J(P/'board.json');self.assertEqual(len(d['rows']),128)
  old={r['key']:r for r in J(C/'board.json')['rows']}
  for r in d['rows']:
   orig=old[r['original_historical']]
   self.assertEqual(r['physical_release'],orig['physical_release'])
   self.assertEqual(r['gain'],orig['gain'])
   self.assertEqual(r['body'],orig['body']);self.assertIsInstance(r['body'],str)
   if r['condition']=='historical':self.assertEqual(r['pcm_sha'],orig['pcm_sha'])
  for p in d['pairs']:
   self.assertAlmostEqual(p['white_joint'],5.,places=10);self.assertAlmostEqual(p['history_joint'],5.,places=10)
 def test_replay(self):
  d=J(P/'aggregate.json');self.assertEqual(d['actual_w2v'],66);self.assertEqual(d['actual_heads'],576)
  for a in d['results'].values():
   for c in ('clean','historical','white'):
    self.assertEqual(a[c+'|held']['n'],32);self.assertEqual(a[c+'|full']['n'],32)
  for k in ('historical','white'):
   self.assertAlmostEqual(sum(d['power'][k]['broad']['mean_noise_fraction']),1.,places=12)
  self.assertEqual(J(P/'tdt-aggregate.json')['actual'],32)
if __name__=='__main__':unittest.main()
