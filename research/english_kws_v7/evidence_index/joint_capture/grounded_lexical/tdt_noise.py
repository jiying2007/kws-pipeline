"""Pinned Sherpa-ONNX Parakeet TDT int8 observer. Offline freely decoded, no prompt."""
import json,hashlib,time
from pathlib import Path
import numpy as np,sherpa_onnx
from metrics import evidence
P=Path(__file__).resolve().parent;A=P/'assets/tdt';J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
d=J(A/'meta.json');assert d['sha']=='c71fb9dd741f3f98f5149db796c59affd29341f3'and d['cardData']['license']=='cc-by-4.0'
for f in ('encoder.int8.onnx','decoder.int8.onnx','joiner.int8.onnx','tokens.txt'):
 q=A/f;r=next(x for x in d['siblings']if x['rfilename']==f);assert q.stat().st_size==r['size'];assert sha(q)==r['lfs']['sha256']if 'lfs'in r else hashlib.sha1(b'blob '+str(r['size']).encode()+b'\0'+q.read_bytes()).hexdigest()==r['blobId']
m=sherpa_onnx.OfflineRecognizer.from_transducer(tokens=str(A/'tokens.txt'),encoder=str(A/'encoder.int8.onnx'),decoder=str(A/'decoder.int8.onnx'),joiner=str(A/'joiner.int8.onnx'),num_threads=2,sample_rate=16000,feature_dim=80,decoding_method='greedy_search',model_type='nemo_transducer',provider='cpu')
D=J(P/'board.json');Z=np.load(P/'audio.npz');assert sha(P/'audio.npz')==D['archive_sha'];rows=[];clock=time.monotonic()
# Fixed same bounded subset as phone observer, not selected from recognition scores.
for r in D['rows']:
 if not r['selected_for_mask'] or r['arm']=='original' or r['condition']!='5dB':continue
 k=r['key'];x=Z[k];assert H(x)==r['pcm_sha'];stream=m.create_stream();stream.accept_waveform(16000,x.astype(np.float32)/32768.);m.decode_stream(stream);v=stream.result
 # Save all exposed raw token timing, if available. Never invent a word timestamp from missing metadata.
 out=dict(key=k,decoded=v.text,**evidence(v.text,r['expected'],r['foil']),pcm_sha=r['pcm_sha'])
 for f in ('tokens','timestamps','durations','ys_log_probs'):
  q=getattr(v,f,None)
  if q is not None:out[f]=list(q)
 rows.append(out)
 if len(rows)%8==0:print(len(rows),round(time.monotonic()-clock,1),flush=True)
(P/'tdt-noise-mask-receipt.json').write_text(json.dumps(dict(rows=rows,actual_examples=len(rows),model_sha=sha(A/'encoder.int8.onnx'),scope='Pinned CC-BY-4.0 Sherpa INT8 export of NVIDIA Parakeet TDT 0.6B v2; post-exposure diagnostic continuation; all previously registered noisy mask/sham rows, no score-based selection, offline greedy, no gain renormalization, no prompting; token times if exposed, not product streaming.'),ensure_ascii=False,indent=2)+'\n')
