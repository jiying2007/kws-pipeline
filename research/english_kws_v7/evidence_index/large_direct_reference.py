"""Immutable FP32 ONNX reference outputs before sequential PTH admission."""
import sys,json,hashlib,time
from pathlib import Path
import numpy as np,onnxruntime as ort
sys.path[:0]=['v1134/public','v1265_clock']
from zipa_frontend import fbank_native
from clock_contract import checked_singleton_shape
P=Path(__file__).resolve().parent;B=Path('/tmp/v1268_teacher');D=Path('/tmp/v1269_input');J=lambda p:json.load(open(p));h=lambda x:hashlib.sha256(x.tobytes()).hexdigest()
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb')as f:
  for c in iter(lambda:f.read(1<<20),b''):h.update(c)
 return h.hexdigest()
g=P/'large-fp32.onnx';assert g.stat().st_size==1204541420 and sha(g)=='1ea7ea3d0fd85863f5121cd1b729fbb4c41cb804431e780776c48caba3fecdd3'
o=ort.SessionOptions();o.intra_op_num_threads=2;o.inter_op_num_threads=1;o.enable_cpu_mem_arena=False
M=ort.InferenceSession(str(g),o,providers=['CPUExecutionProvider'])
R=J(B/'train-receipt.json');Z=np.load(B/'train-pcm.npz');rr=J(D/'direction-freeze.json')['indices'];ix=[]
for lane in ('A','B','wide'):ix+=[i for i in rr if R['rows'][i]['kind']==lane][:4]
rows=[];out={};feat={};t=time.monotonic()
for i in ix:
 r=R['rows'][i]
 for tag in ('clean','noise'):
  p=Z[f'{i}|{tag}'];assert h(p)==r[tag+'_new_pcm_sha'];f=fbank_native(p)
  y,ll=M.run(None,dict(x=f[None],x_lens=np.array([len(f)],np.int64)));n=checked_singleton_shape(len(f),y.shape,[int(ll[0])]);k=f'{i}|{tag}';out[k]=y[0];feat[k]=f
  rows.append(dict(i=i,tag=tag,key=k,lane=r['kind'],pcm_sha=h(p),feature_sha=h(f),post_sha=h(y[0]),rows=n));print('fp32',k,n,flush=True)
np.savez_compressed(P/'reference-post.npz',**out);np.savez_compressed(P/'reference-features.npz',**feat)
(P/'reference-receipt.json').write_text(json.dumps(dict(scope='fixed Large FP32 singleton actual raw log probs, ordinary TRAIN internal held clean/noisy; exact graph SHA; no target',graph_sha=sha(g),rows=rows,forwards=len(rows),post_sha=sha(P/'reference-post.npz'),feature_sha=sha(P/'reference-features.npz'),seconds=time.monotonic()-t),indent=2)+'\n')
print('reference done',flush=True)
