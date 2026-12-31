import json,hashlib,subprocess
from pathlib import Path
p=Path(__file__).resolve().parent/'assets/tdt';d=json.load(open(p/'meta.json'));assert d['sha']=='c71fb9dd741f3f98f5149db796c59affd29341f3' and d['cardData']['license']=='cc-by-4.0'
for f in ('README.md','tokens.txt','decoder.int8.onnx','joiner.int8.onnx','encoder.int8.onnx'):
 r=next(x for x in d['siblings']if x['rfilename']==f);q=p/f
 if not q.exists():subprocess.run(['curl','-fLsS','--max-time','180',f"https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/resolve/{d['sha']}/{f}",'-o',str(q)],check=True)
 assert q.stat().st_size==r['size']
 if 'lfs'in r:
  with q.open('rb')as fd:assert hashlib.file_digest(fd,'sha256').hexdigest()==r['lfs']['sha256']
 else:assert hashlib.sha1(b'blob '+str(r['size']).encode()+b'\0'+q.read_bytes()).hexdigest()==r['blobId']
 print(f,q.stat().st_size,flush=True)
