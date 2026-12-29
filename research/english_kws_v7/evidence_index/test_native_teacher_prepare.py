"""Focused source-conversion contract checks; no model weights required."""
import unittest,ast,json,hashlib,subprocess,sys
from pathlib import Path
P=Path(__file__).resolve().parent
class Test(unittest.TestCase):
 def test_upstream_git_sha(self):
  r=json.load(open(P/'upstream-receipt.json'))
  for f in r['files']:
   b=(P/'upstream'/f['path']).read_bytes()
   self.assertEqual(hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest(),f['git_blob'])
 def test_no_k2_dependency(self):
  t=ast.parse((P/'eval_native/scaling.py').read_text())
  self.assertFalse(any(isinstance(n,ast.Name)and n.id=='k2' for n in ast.walk(t)))
  self.assertFalse(any(isinstance(n,ast.Import)and any(a.name=='k2'for a in n.names)for n in ast.walk(t)))
 def test_deterministic_conversion(self):
  p=P/'eval_native/scaling.py';a=p.read_bytes()
  subprocess.run([sys.executable,str(P/'prepare_eval.py')],check=True,capture_output=True)
  self.assertEqual(a,p.read_bytes())
 def test_only_stated_core_sources(self):
  for k in ('zipformer.py','subsampling.py','encoder_interface.py','scaling_converter.py'):
   self.assertEqual((P/'upstream/zipformer_crctc'/k).read_bytes(),(P/'eval_native'/k).read_bytes())
if __name__=='__main__':unittest.main()
