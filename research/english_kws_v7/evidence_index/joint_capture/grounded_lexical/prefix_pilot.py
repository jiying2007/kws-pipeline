"""Retrospective bounded prefix preflight on exposed V1320 VB pairs.
Every input is exactly the already received PCM prefix. Reference marks only define offline scoring schedule."""
import json,hashlib,time
from pathlib import Path
import numpy as np,sherpa_onnx
P=Path(__file__).resolve().parent;R=P.parent/'v1320_grounded';A=R/'assets/tdt';J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
d=J(A/'meta.json');assert d['sha']=='c71fb9dd741f3f98f5149db796c59affd29341f3'
for f in ('encoder.int8.onnx','decoder.int8.onnx','joiner.int8.onnx','tokens.txt'):
 q=A/f;r=next(x for x in d['siblings']if x['rfilename']==f);assert q.stat().st_size==r['size'];assert sha(q)==r['lfs']['sha256']if 'lfs'in r else hashlib.sha1(b'blob '+str(r['size']).encode()+b'\0'+q.read_bytes()).hexdigest()==r['blobId']
model=sherpa_onnx.OfflineRecognizer.from_transducer(tokens=str(A/'tokens.txt'),encoder=str(A/'encoder.int8.onnx'),decoder=str(A/'decoder.int8.onnx'),joiner=str(A/'joiner.int8.onnx'),num_threads=3,sample_rate=16000,feature_dim=80,decoding_method='greedy_search',model_type='nemo_transducer',provider='cpu')
D=J(R/'board.json');Z=np.load(R/'audio.npz');assert sha(R/'audio.npz')==D['archive_sha'];rows=[];clock=time.monotonic()
pairs={r['pair']:r for r in D['maskplan']if r['family']in (0,1)};assert len(pairs)==4
for r in D['rows']:
 if r['arm']!='original'or r['pair']not in pairs:continue
 k=r['key'];x=Z[k];assert H(x)==r['pcm_sha'];q=pairs[r['pair']];start=min(a for a,b in q['spans']);end=max(b for a,b in q['spans'])
 # True common global 80ms clock. One pre-body control; seven post-common-end releases.
 pre=(start//1280)*1280;post=((end+1279)//1280)*1280
 releases=[pre]+[post+j*1280 for j in range(7)if post+j*1280<=len(x)]
 assert len(set(releases))==len(releases) and releases[0]<post
 for t in releases:
  a=x[:t].astype(np.float32)/32768.;stream=model.create_stream();stream.accept_waveform(16000,a);model.decode_stream(stream);v=stream.result
  rows.append(dict(key=k,pair=r['pair'],root=r['root'],role=r['role'],condition=r['condition'],body=r['body'],foil=r['foil_body'],release=t,body_end=r['body_interval'][1],pre=t==pre,decoded=v.text,tokens=list(v.tokens),timestamps=list(v.timestamps),durations=list(v.durations),prefix_sha=H(x[:t]),pcm_sha=r['pcm_sha']))
 if len(rows)%8==0:print(len(rows),round(time.monotonic()-clock,1),flush=True)
(P/'receipt.json').write_text(json.dumps(dict(rows=rows,actual_examples=len(rows),model_sha=sha(A/'encoder.int8.onnx'),scope='Exposed V1320 pairs, two VB families × two engines × two roles × clean/5dB. Physical 80ms grid, one preword control and seven post-common-end releases if available. Same-prefix offline reruns, no streaming claim, no fit. Native body marks used only to define diagnostic release schedule.'),indent=2)+'\n');print('done',len(rows))
