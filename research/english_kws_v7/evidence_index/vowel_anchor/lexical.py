"""Independent frozen lexical observer on physical crop intervention.
Selected exposed TRAIN discordant cases; not a new CHECK or pronunciation proof."""
from pathlib import Path
import sys,json,hashlib,collections,re
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent;B=R/'v1342_unknown_alignment'
sys.path.insert(0,str(R/'v1320_grounded/deps'));import sherpa_onnx
J=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
H=lambda x:hashlib.sha256(x.tobytes()).hexdigest()
def key(r):return json.dumps([r['parts'],r['body'],r['family'],r.get('carrier'),r.get('role'),r.get('onset')])
def main():
 d=J(B/'manifest.json');t=J(B/'teacher.json');tr={r['key']:r for r in t['rows']};obs=J(P/'receipt.json');g=collections.defaultdict(dict)
 for r in obs:
  if r['kind']=='vowel':g[(r['pair'],r['position'],r['phone'])][r['root']]=r
 # Deterministic first 12 distinct cases of expected piper support / kitten weak.
 selected=sorted(set(k[0]for k,v in g.items()if set(v)=={'piper','kitten'} and v['piper']['bands']['80']['expected']>=.2 and v['kitten']['bands']['80']['expected']<.2))[:12]
 if len(selected)!=12:raise ValueError('selection')
 rows={r['key']:r for r in d['rows']if r['condition']=='clean'and r['split']=='TRAIN'and r['pair']in selected};raw={};pair=0
 for folder in ('v1326_broad_phone','v1327_context_diversity','v1335_juncture','v1336_causal_aux'):
  D={};Z={}
  for root in ('piper','kitten'):
   f=R/folder;j=J(f/(root+'-renders.json'));a=f/(root+'-renders.npz')
   if sha(a)!=j['archive_sha']:raise ValueError('origin archive')
   D[root]={key(r):r for r in j['rows']if r['source']!='kitten-eleanor'};Z[root]=np.load(a)
  for k in sorted(D['kitten']):
   if pair in selected:
    for root in ('piper','kitten'):
     r=D[root][k];x=Z[root][r['key']]
     if H(x)!=r['sha']:raise ValueError('origin')
     y=np.pad(x.astype(float),(3200,3200));y=np.rint(y*min(1.,32100/max(1.,np.max(abs(y))))).astype(np.int16);kk=f'TRAIN|{pair}|{root}|clean'
     if H(y)!=rows[kk]['pcm_sha'] or H(y)!=tr[kk]['pcm_sha']:raise ValueError('PCM')
     raw[kk]=y
   pair+=1
 A=R/'v1320_grounded/assets/tdt';m=J(A/'meta.json')
 if m['sha']!='c71fb9dd741f3f98f5149db796c59affd29341f3'or m['cardData']['license']!='cc-by-4.0':raise ValueError('model provenance')
 for name in ('encoder.int8.onnx','decoder.int8.onnx','joiner.int8.onnx','tokens.txt'):
  p=A/name;v=next(r for r in m['siblings']if r['rfilename']==name)
  if p.stat().st_size!=v['size']:raise ValueError('size')
  if 'lfs'in v:
   if sha(p)!=v['lfs']['sha256']:raise ValueError('model')
  elif hashlib.sha1(b'blob '+str(v['size']).encode()+b'\0'+p.read_bytes()).hexdigest()!=v['blobId']:raise ValueError('tokens')
 model=sherpa_onnx.OfflineRecognizer.from_transducer(tokens=str(A/'tokens.txt'),encoder=str(A/'encoder.int8.onnx'),decoder=str(A/'decoder.int8.onnx'),joiner=str(A/'joiner.int8.onnx'),num_threads=2,sample_rate=16000,feature_dim=80,decoding_method='greedy_search',model_type='nemo_transducer',provider='cpu')
 out=collections.defaultdict(collections.Counter);receipt=[]
 for k,r in rows.items():
  x=raw[k];s,e=r['body_span'];expected=r['body'].lower()
  for label,pad in (('full',None),('nominal',0),('80',1280),('160',2560)):
   a,b=(0,len(x))if pad is None else (max(0,int(s)-pad),min(len(x),int(np.ceil(e))+pad))
   y=x if pad is None else np.pad(x[a:b],(3200,3200));stream=model.create_stream();stream.accept_waveform(16000,y.astype(np.float32)/32768);model.decode_stream(stream);v=stream.result;words=re.findall(r"[a-z]+",v.text.lower());present=expected in words
   o=out[r['root']+'|'+label];o['rows']+=1;o['expected_token']+=int(present);o['sole_token']+=int(words==[expected]);receipt.append(dict(key=k,arm=label,span=[a,b],pcm_sha=H(y),expected=expected,decode=v.text,present=present,sole=words==[expected]))
  print(k,flush=True)
 result=dict(scope='Exposed selected weak-vowel diagnostic, independent lexical model, unprompted greedy, no rescaling; crops padded equally; strict spelling token, not phone truth',selected_pairs=selected,actual_encoders=len(receipt),model_sha=sha(A/'encoder.int8.onnx'),groups=out)
 (P/'lexical-aggregate.json').write_text(json.dumps(result,indent=2)+'\n');(P/'lexical-receipt.json').write_text(json.dumps(receipt,separators=(',',':'))+'\n')
if __name__=='__main__':main()
