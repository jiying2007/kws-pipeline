"""Same ordinary lexical panel, native duration alignment. No target wake words."""
import json,hashlib,sys
from pathlib import Path
import numpy as np,onnxruntime as ort
from scipy.signal import resample_poly
P=Path(__file__).resolve().parent;R=P.parent;J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
root=sys.argv[1];D=J(P/'design.json');O=ort.SessionOptions();O.intra_op_num_threads=2;O.inter_op_num_threads=1;O.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
if root=='piper':
 from piper_tts import PiperVoice
 A=R/'v1317_new_roots/assets/piper';assert sha(A/'piper.onnx')=='10bb85e071d616fcf4071f369f1799d0491492ab3c5d552ec19fb548fac13195';assert sha(A/'piper.json')=='b471dc60d2d8335e819c393d196d6fbf792817f40051257b269878505bc9afb3'
 c=J(A/'piper.json');inv=c['phoneme_id_map'];voice=PiperVoice.load(str(A/'piper.onnx'),config_path=str(A/'piper.json'));M=ort.InferenceSession(str(A/'marked.onnx'),O,providers=['CPUExecutionProvider']);B=ort.InferenceSession(str(A/'piper.onnx'),O,providers=['CPUExecutionProvider'])
else:
 A=R/'v1310_kitten/assets';sys.path.insert(0,str(A.parent));from native import encode,style_row
 api=J(A/'model-blobs.json');assert api['sha']=='a5632deac7d92f6178db814d933eba746a97f2dc'and api['cardData']['license']=='apache-2.0'
 meta={r['rfilename']:r for r in api['siblings']}
 for f in ['config.json','vocab.json','voices_en.npz','kitten_tts_2_pico_en.onnx']:
  a=A/f;r=meta[f];assert a.stat().st_size==r['size'];assert sha(a)==r['lfs']['sha256']if 'lfs'in r else hashlib.sha1(b'blob '+str(r['size']).encode()+b'\0'+a.read_bytes()).hexdigest()==r['blobId']
 V=J(A/'vocab.json');Z=np.load(A/'voices_en.npz');M=ort.InferenceSession(str(A/'kitten_tts_2_pico_en.onnx'),O,providers=['CPUExecutionProvider'])
rows=[];out={};par=[]
for r in D['rows']:
 if r['root']!=root:continue
 n=r['body_index'];sid=r['source'].split('-')[1]
 if root=='piper':
  s=voice.phonemize(r['expected'].capitalize()+'.');assert len(s)==1;s=s[0];seq=voice.phonemes_to_ids(s);assert seq[:2]==[1,0]
  boundaries=[-1]+[i for i,v in enumerate(s)if v==' ']+[len(s)];assert len(boundaries)==len(r['words'])+1,(r['expected'],s)
  lo,hi=boundaries[n]+1,boundaries[n+1];start=2+sum(len(inv[x])+1 for x in s[:lo]);end=2+sum(len(inv[x])+1 for x in s[:hi]);endtwo=2+sum(len(inv[x])+1 for x in s[:boundaries[n+2]])
  ids=np.array([seq],np.int64);args=dict(input=ids,input_lengths=np.array([len(seq)],np.int64),scales=np.array([0.,1.,0.],np.float32),sid=np.array([int(sid)],np.int64));x,d=M.run(None,args);x=x.reshape(-1);d=d.reshape(-1)
  # Verify raw graph exact parity for all renders, not just a fixture.
  raw=B.run(None,args)[0].reshape(-1);assert raw.shape==x.shape;err=float(np.max(abs(raw-x)));assert err<1e-5
  z=np.clip(np.rint(resample_poly(x.astype(float)*.75*32768,320,441)),-32768,32767).astype(np.int16);zz=np.clip(np.rint(resample_poly(raw.astype(float)*.75*32768,320,441)),-32768,32767).astype(np.int16);lsb=int(np.max(abs(z.astype(int)-zz.astype(int))));assert lsb<=1
  par.append(dict(i=r['i'],max_float=err,max_lsb=lsb));ratio=320/441;hop=256;symbols=''.join(s)
 else:
  ids,groups,symbols=encode(r['parts'],V);lo=sum(len(x)for x in r['parts'][:n]);hi=lo+len(r['parts'][n]);start=groups[lo][0];end=groups[hi-1][1];endtwo=groups[hi+len(r['parts'][n+1])-1][1]
  x,d=M.run(None,dict(input_ids=ids,style=style_row(Z[sid],ids),speed=np.array([1.],np.float32)));x=x.reshape(-1);d=d.reshape(-1);z=np.clip(np.rint(resample_poly(x.astype(float)*.75*32768,2,3)),-32768,32767).astype(np.int16);ratio=2/3;hop=600
 assert len(d)==ids.shape[1] and np.isfinite(x).all();a=round(float(sum(d[:start]))*hop*ratio);b=round(float(sum(d[:end]))*hop*ratio);assert 0<=a<b<=len(z)
 c2=round(float(sum(d[:endtwo]))*hop*ratio);assert b<c2<=len(z)
 key=str(r['i']);out[key]=z;rows.append(dict(r,key=key,two_span=[a,c2],two_token_span=[start,endtwo],sha=H(z),samples=len(z),symbols=symbols,ids=ids[0].tolist(),body_span=[a,b],duration=d.tolist(),body_token_span=[start,end],hop=hop,ratio=ratio,clipped=int((abs(z.astype(int))>=32767).sum())))
 if len(rows)%8==0:print(root,len(rows),flush=True)
assert len(rows)==56 and len(set(r["sha"]for r in rows))==56
np.savez_compressed(P/(root+'-renders.npz'),**out);(P/(root+'-renders.json')).write_text(json.dumps(dict(rows=rows,archive_sha=sha(P/(root+'-renders.npz')),parity=par,scope='Native durations are alignment proposals, not human truth. Piper text+PAD, fixed deterministic graph; Kitten direct phoneme route, distinct frontend.'),indent=2)+'\n')
