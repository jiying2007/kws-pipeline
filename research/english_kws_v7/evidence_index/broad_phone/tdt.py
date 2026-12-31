import json,hashlib,time,sys,collections
from pathlib import Path
import numpy as np,sherpa_onnx
P=Path(__file__).resolve().parent;R=P.parent/'v1320_grounded';A=R/'assets/tdt';sys.path.insert(0,str(R));from metrics import evidence,located,words;from tdt_spans import word_spans
J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
d=J(A/'meta.json');assert d['sha']=='c71fb9dd741f3f98f5149db796c59affd29341f3'
for f in ('encoder.int8.onnx','decoder.int8.onnx','joiner.int8.onnx','tokens.txt'):
 q=A/f;r=next(x for x in d['siblings']if x['rfilename']==f);assert q.stat().st_size==r['size'];assert sha(q)==r['lfs']['sha256']if 'lfs'in r else hashlib.sha1(b'blob '+str(r['size']).encode()+b'\0'+q.read_bytes()).hexdigest()==r['blobId']
D=J(P/'board.json');Z=np.load(P/'audio.npz');assert sha(P/'audio.npz')==D['archive_sha'];m=sherpa_onnx.OfflineRecognizer.from_transducer(tokens=str(A/'tokens.txt'),encoder=str(A/'encoder.int8.onnx'),decoder=str(A/'decoder.int8.onnx'),joiner=str(A/'joiner.int8.onnx'),num_threads=2,sample_rate=16000,feature_dim=80,decoding_method='greedy_search',model_type='nemo_transducer',provider='cpu');rows=[]
for r in D['rows']:
 if not r['split'].startswith('held'):continue
 x=Z[r['key']];assert H(x)==r['pcm_sha'];s=m.create_stream();s.accept_waveform(16000,x.astype(np.float32)/32768.);m.decode_stream(s);v=s.result
 a=dict(key=r['key'],decoded=v.text,**evidence(v.text,r['expected'],r['foil']),tokens=list(v.tokens),timestamps=list(v.timestamps),durations=list(v.durations),pcm_sha=r['pcm_sha']);sp=word_spans(a['tokens'],a['timestamps'],a['durations'])if a['tokens']and len(a['tokens'])==len(a['timestamps'])==len(a['durations'])else [];a['located']=bool(sp)and [q['word']for q in sp]==words(a['decoded'])and located(sp,r['body'],r['body_interval']);rows.append(a)
 if len(rows)%16==0:print(len(rows),flush=True)
(P/'tdt-receipt.json').write_text(json.dumps(dict(rows=rows,model_sha=sha(A/'encoder.int8.onnx'),actual=len(rows)),indent=2)+'\n')

lookup={r['key']:r for r in D['rows']};g=collections.defaultdict(list)
for a in rows:
 r=lookup[a['key']];g[r['condition'],str(r['family'])].append((r,a));g[r['condition'],r['split']].append((r,a));g[r['condition'],'all'].append((r,a))
out={}
for k,rs in g.items():
 pairs=collections.defaultdict(list)
 for r,a in rs:pairs[r['pair']].append(a)
 assert all(len(a)==2 for a in pairs.values())
 out['|'.join(k)]=dict(n=len(rs),unique=sum(a['unique_body'] for r,a in rs),located=sum(a['unique_body'] and a['located']for r,a in rs),pairs=len(pairs),complete_located=sum(all(a['unique_body'] and a['located']for a in z)for z in pairs.values()))
(P/'tdt-aggregate.json').write_text(json.dumps(dict(actual=len(rows),model_sha=sha(A/'encoder.int8.onnx'),aggregate=out,scope='Offline TDT free decoding; nominal word location proxy, not causal word end.'),indent=2)+'\n')
print(out)
