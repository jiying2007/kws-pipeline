import json,hashlib,sys
from pathlib import Path
import numpy as np,onnxruntime as ort
from scipy.signal import resample_poly
P=Path(__file__).resolve().parent;R=P.parent;A=R/'v1310_kitten/assets';sys.path.insert(0,str(A.parent));from marks import map_spans;from native import encode,style_row
J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
api=J(A/'model-blobs.json');assert api['sha']=='a5632deac7d92f6178db814d933eba746a97f2dc'and api['cardData']['license']=='apache-2.0'
files=['config.json','vocab.json','voices_en.npz','kitten_tts_2_pico_en.onnx'];meta={r['rfilename']:r for r in api['siblings']}
for f in files:
 a=A/f;r=meta[f];assert a.stat().st_size==r['size'];assert sha(a)==r['lfs']['sha256']if 'lfs'in r else hashlib.sha1(b'blob '+str(r['size']).encode()+b'\0'+a.read_bytes()).hexdigest()==r['blobId']
D=J(P/'design.json');V=J(A/'vocab.json');Z=np.load(A/'voices_en.npz');opt=ort.SessionOptions();opt.intra_op_num_threads=2;opt.inter_op_num_threads=1;S=ort.InferenceSession(str(A/'kitten_tts_2_pico_en.onnx'),opt,providers=['CPUExecutionProvider']);rows=[];out={}
for r in D['rows']:
 if not r['source'].startswith('kitten'):continue
 voice=r['source'].split('-')[1];ids,groups,symbols=encode(r['parts'],V);x,ds=S.run(None,dict(input_ids=ids,style=style_row(Z[voice],ids),speed=np.array([1.],np.float32)));x=x.reshape(-1);ds=ds.reshape(-1);assert np.isfinite(x).all()and len(ds)==ids.shape[1]
 z=np.clip(np.rint(resample_poly(x.astype(float)*.75*32768,2,3)),-32768,32767).astype(np.int16);spans=map_spans(ds,groups,600,2,3,len(x),len(z));k=str(r['i']);out[k]=z;rows.append(dict(r,origin=k,sha=H(z),samples=len(z),native_samples=len(x),hop=600,ratio=[2,3],duration=ds.tolist(),ids=ids[0].tolist(),groups=groups,spans=spans,critical_span=spans[r['critical']],clipped=int((abs(z.astype(int))>=32767).sum())))
assert len(rows)==96 and len(set(r['sha']for r in rows))==96
np.savez_compressed(P/'kitten-renders.npz',**out);(P/'kitten-renders.json').write_text(json.dumps(dict(rows=rows,archive_sha=sha(P/'kitten-renders.npz'),model_sha=sha(A/'kitten_tts_2_pico_en.onnx'),asset_revision=api['sha']),indent=2)+'\n');print(len(rows))
