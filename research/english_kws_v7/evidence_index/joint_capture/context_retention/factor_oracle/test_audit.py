import json,unittest
from pathlib import Path
import numpy as np
from audit import normalize,split,join,factors
P=Path(__file__).resolve().parent
class AuditTest(unittest.TestCase):
 def test_factorization(self):
  rng=np.random.default_rng(10)
  a,b=rng.normal(size=(20,26)),rng.normal(size=(20,26))
  am,ai=split(a);bm,bi=split(b)
  np.testing.assert_allclose(join(am,ai),normalize(a),atol=1e-12)
  np.testing.assert_allclose(join(bm,bi),normalize(b),atol=1e-12)
  m,q,_=factors(a,b)
  self.assertTrue(np.all(m>=-1e-12)and np.all(q>=-1e-12))
 def test_oracle(self):
  d=json.loads((P/'aggregate.json').read_text())
  self.assertEqual(d['evaluations'],1536)
  full=d['arms']['w2v_hidden12-full']
  self.assertEqual([full[k]['held']['unique']for k in ('no_swap','mass','identity','both')],[1,2,3,14])
  self.assertEqual([full[k]['held']['n']for k in full],[32]*4)
  self.assertEqual(d['clean_eligible']['w2v_hidden12-full']['arms']['identity'],dict(within=3,outside=0))
 def test_old_retention(self):
  d=json.loads((P/'aggregate.json').read_text())['old_train_kl'];full=d['w2v_hidden12-full'];kd=d['w2v_hidden12-full_kd']
  self.assertAlmostEqual(full['mass']+full['weighted_identity'],full['total'],places=12);self.assertAlmostEqual(kd['mass']+kd['weighted_identity'],kd['total'],places=12)
  self.assertLess(kd['mass'],full['mass']);self.assertLess(kd['weighted_identity'],full['weighted_identity'])
if __name__=='__main__':unittest.main()
