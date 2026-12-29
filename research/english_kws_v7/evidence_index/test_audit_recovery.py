import unittest,tempfile,json,hashlib,zipfile
from pathlib import Path
from audit_recovery import audit
class Recovery(unittest.TestCase):
 def case(self,kind='dict',unsafe=False,bad=False):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'a.zip';name='../x' if unsafe else 'x';b=b'value';sha=hashlib.sha256(b).hexdigest()
   r={'bytes':len(b),'sha256':('0'*64 if bad else sha)}
   m={name:r} if kind=='dict' else [{**r,'member':name}] if kind=='list' else {name:r['sha256']}
   with zipfile.ZipFile(p,'w') as f:f.writestr(name,b);f.writestr('manifest.json',json.dumps(m))
   inv=Path(d)/'inv.json';inv.write_text(json.dumps({'schema':'kws-private-archive-inventory-v1','archives':[{'key':'A-1','path':'/a.zip','bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}]}))
   return audit(d,inv)
 def test_legacy_dict_and_list(self):
  for k in ('dict','list','hash'):self.assertEqual(self.case(k)[0]['member_sha_checked'],1)
 def test_traversal(self):
  with self.assertRaises(ValueError):self.case(unsafe=True)
 def test_bad_member(self):
  with self.assertRaises(ValueError):self.case(bad=True)
if __name__=='__main__':unittest.main()
