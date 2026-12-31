import json,hashlib,subprocess
from pathlib import Path
P=Path(__file__).resolve().parent/'assets'
for k,repo,assets in [('whisper','openai/whisper-tiny.en',['config.json','generation_config.json','preprocessor_config.json','tokenizer.json','tokenizer_config.json','vocab.json','merges.txt','normalizer.json','special_tokens_map.json','added_tokens.json','model.safetensors']),('w2v','facebook/wav2vec2-base-960h',['config.json','preprocessor_config.json','tokenizer_config.json','vocab.json','special_tokens_map.json','model.safetensors'])]:
 d=json.load(open(P/k/'meta.json'));assert d['cardData']['license']=='apache-2.0';rev=d['sha'];files={x['rfilename']:x for x in d['siblings']}
 for f in assets:
  if f not in files:continue
  p=P/k/f;url=f'https://huggingface.co/{repo}/resolve/{rev}/{f}';x=files[f]
  if not p.exists():subprocess.run(['curl','-fLsS','--max-time','150',url,'-o',str(p)],check=True)
  assert p.stat().st_size==x['size'], (f,p.stat().st_size,x['size'])
  if 'lfs'in x:
   with p.open('rb')as fd:assert hashlib.file_digest(fd,'sha256').hexdigest()==x['lfs']['sha256']
  else:assert hashlib.sha1(b'blob '+str(x['size']).encode()+b'\0'+p.read_bytes()).hexdigest()==x['blobId']
  print(k,f,p.stat().st_size,flush=True)
