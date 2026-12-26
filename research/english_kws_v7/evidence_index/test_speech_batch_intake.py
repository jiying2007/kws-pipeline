import unittest,tempfile,wave,shutil
from pathlib import Path
import numpy as np
from speech_batch_intake import inspect_wav,verify_batch,sha256
class TestSpeechBatchIntake(unittest.TestCase):
 def test_missing_and_exact_provenance(self):
  with tempfile.TemporaryDirectory()as d:
   p=Path(d)/'a.wav';x=np.rint(1200*np.sin(np.arange(16000)*.1)).astype('<i2')
   with wave.open(str(p),'wb')as w:w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000);w.writeframes(x.tobytes())
   q=[dict(id='one',source='native'),dict(id='two',source='native')]
   a=[dict(id='one',source='local',model_id='model',voice_id='v',file='a.wav',raw_sha256=sha256(p))]
   r=verify_batch(q,a,d);self.assertEqual(r[0]['status'],'REJECTED');self.assertIn('SOURCE_OR_MODEL_VOICE_RECEIPT',r[0]['reasons']);self.assertEqual(r[1]['status'],'NOT_RUN_NO_ORIGINAL_RECEIPT')
   a[0]['source']='native';r=verify_batch(q,a,d);self.assertEqual(r[0]['status'],'QC_ONLY_PASS')
 def test_duplicate_and_hash(self):
  with tempfile.TemporaryDirectory()as d:
   p=Path(d)/'a.wav';x=np.rint(1200*np.sin(np.arange(16000)*.1)).astype('<i2')
   with wave.open(str(p),'wb')as w:w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000);w.writeframes(x.tobytes())
   shutil.copyfile(p,Path(d)/'b.wav')
   q=[dict(id=i,source='native')for i in ('one','two')]
   a=[dict(id=i,source='native',model_id='model',voice_id='v',file=f,raw_sha256=sha256(p))for i,f in [('one','a.wav'),('two','b.wav')]]
   r=verify_batch(q,a,d);self.assertIn('DUPLICATE_PCM',r[1]['reasons']);a[0]['raw_sha256']='x';self.assertIn('BYTE_HASH',verify_batch(q,a,d)[0]['reasons'])
 def test_reject_path_and_clipping(self):
  with tempfile.TemporaryDirectory()as d:
   p=Path(d)/'a.wav';x=np.full(16000,32767,'<i2')
   with wave.open(str(p),'wb')as w:w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000);w.writeframes(x.tobytes())
   q=[dict(id='one',source='native')];a=[dict(id='one',source='native',model_id='m',voice_id='v',file='a.wav',raw_sha256=sha256(p))]
   self.assertIn('CLIP',verify_batch(q,a,d)[0]['reasons']);a[0]['file']='../a.wav';self.assertIn('PCM_READ_OR_FORMAT',verify_batch(q,a,d)[0]['reasons'])
