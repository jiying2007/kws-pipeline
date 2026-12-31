import json, unittest
from pathlib import Path
P=Path(__file__).resolve().parent
class TransferReceipt(unittest.TestCase):
 def test_factorial(self):
  d=json.loads((P/'aggregate.json').read_text())
  self.assertEqual(d['evaluations'],1152)
  for rows in d['results'].values():
   self.assertEqual(len(rows),8)
   for r in rows.values():
    self.assertEqual(r['n'],12);self.assertEqual(r['pairs'],6)
    self.assertLessEqual(2*r['complete'],r['unique'])
    self.assertLessEqual(r['unique']+r['foil'],r['n'])
 def test_baseline(self):
  d=json.loads((P/'aggregate.json').read_text())['results']
  self.assertEqual(sum(v['unique'] for v in d['w2v_hidden6-frozen'].values()),80)
  self.assertEqual(sum(v['unique'] for v in d['w2v_hidden12-frozen'].values()),56)
 def test_receipt(self):
  d=json.loads((P/'receipt.json').read_text())
  for r in d.values():
   self.assertEqual(len(r),96);self.assertEqual(len({v['key'] for v in r}),96)
  a={v['key'] for v in next(iter(d.values()))}
  self.assertTrue(all({v['key'] for v in r}==a for r in d.values()))
if __name__=='__main__':unittest.main()
