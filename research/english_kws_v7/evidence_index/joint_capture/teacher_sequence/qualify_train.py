"""Freeze teacher receipts for all 192 V1320 exposed training examples. Reuse existing 48 originals."""
import json,hashlib,time,sys
from pathlib import Path
import numpy as np,sherpa_onnx
P=Path(__file__).resolve().parent;R=P.parent/'v1320_grounded';A=R/'assets/tdt';sys.path.insert(0,str(R));from metrics import evidence,located,words
from tdt_spans import word_spans
J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
d=J(A/'meta.json');assert d['sha']=='c71fb9dd741f3f98f5149db796c59affd29341f3'and d['cardData']['license']=='cc-by-4.0'
for f in ('encoder.int8.onnx','decoder.int8.onnx','joiner.int8.onnx','tokens.txt'):
 q=A/f;r=next(x for x in d['siblings']if x['rfilename']==f);assert q.stat().st_size==r['size'];assert sha(q)==r['lfs']['sha256']if 'lfs'in r else hashlib.sha1(b'blob '+str(r['size']).encode()+b'\0'+q.read_bytes()).hexdigest()==r['blobId']
D=J(R/'board.json');Z=np.load(R/'audio.npz');assert sha(R/'audio.npz')==D['archive_sha'];old=J(R/'tdt-receipt.json');assert old['model_sha']==sha(A/'encoder.int8.onnx')
base={r['key']:r for r in D['rows']if r['arm']=='original'};cache={r['key']:r for r in old['rows']if r['key']in base};assert len(cache)==48 and len(base)==192
m=sherpa_onnx.OfflineRecognizer.from_transducer(tokens=str(A/'tokens.txt'),encoder=str(A/'encoder.int8.onnx'),decoder=str(A/'decoder.int8.onnx'),joiner=str(A/'joiner.int8.onnx'),num_threads=3,sample_rate=16000,feature_dim=80,decoding_method='greedy_search',model_type='nemo_transducer',provider='cpu');rows=[];actual=0;clock=time.monotonic()
for k,r in base.items():
 x=Z[k];assert H(x)==r['pcm_sha']
 if k in cache:
  q=cache[k];assert q['pcm_sha']==r['pcm_sha'];q=dict(q,reused=True)
 else:
  s=m.create_stream();s.accept_waveform(16000,x.astype(np.float32)/32768.);m.decode_stream(s);v=s.result
  q=dict(key=k,decoded=v.text,**evidence(v.text,r['expected'],r['foil']),pcm_sha=r['pcm_sha'],tokens=list(v.tokens),timestamps=list(v.timestamps),durations=list(v.durations),reused=False);actual+=1
 span=word_spans(q['tokens'],q['timestamps'],q['durations']) if q['tokens'] and len(q['tokens'])==len(q['timestamps'])==len(q['durations']) else []
 q['located']= bool(span)and [x['word']for x in span]==words(q['decoded']) and located(span,r['body'],r['body_interval']);q['qualifies']=q['body_correct']and q['unique_body']and q['located'];rows.append(q)
 if len(rows)%16==0:print(len(rows),actual,sum(x['qualifies']for x in rows),round(time.monotonic()-clock,1),flush=True)
groups={}
for q in rows:
 r=base[q['key']];g=groups.setdefault((r['pair'],r['condition']),{});assert r['role']not in g;g[r['role']]=q
assert all(set(g)=={0,1}for g in groups.values())
for g in groups.values():
 weight=(.35,.65,1.)[sum(q['qualifies']for q in g.values())]
 for q in g.values():q['pair_weight']=weight
(P/'train-teacher-receipt.json').write_text(json.dumps(dict(rows=rows,actual_examples=actual,reused=48,model_sha=sha(A/'encoder.int8.onnx'),scope='V1320 exposed TRAIN only. Same full visible teacher as prior. Strict free body/carrier identification and approximate token span near native mark support pair-balanced weights 0.35/0.65/1; no row filtered or relabeled. Not timestamp supervision or teacher probability matching.'),indent=2)+'\n')
