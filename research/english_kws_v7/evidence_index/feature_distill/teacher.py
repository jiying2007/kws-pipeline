"""Frozen layer-6 teacher on synthetic TRAIN PCM, SHA-matched caches only.
Clean targets reused for physically synchronous noisy views. Full-context targets
are offline supervision rather than causal truth; prefix discrepancy is audited."""
import json,hashlib,time
from pathlib import Path
import numpy as np,torch
P=Path(__file__).resolve().parent;R=P.parent;B=R/'v1344_interval_train'
J=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
H=lambda x:hashlib.sha256(x.tobytes()).hexdigest()
def key(r):return json.dumps([r['parts'],r['body'],r['family'],r.get('carrier'),r.get('role'),r.get('onset')])
def main():
 from transformers import Wav2Vec2ForCTC,Wav2Vec2Processor
 D=J(B/'manifest.json');rows=[r for r in D['rows']if r['split']=='TRAIN'and r['condition']=='clean'];raw={};pair=0
 for folder in ('v1326_broad_phone','v1327_context_diversity','v1335_juncture','v1336_causal_aux'):
  D0={};Z={}
  for root in ('piper','kitten'):
   f=R/folder;j=J(f/(root+'-renders.json'));a=f/(root+'-renders.npz')
   if sha(a)!=j['archive_sha']:raise ValueError('archive')
   D0[root]={key(r):r for r in j['rows']if r['source']!='kitten-eleanor'};Z[root]=np.load(a)
  for k in sorted(D0['kitten']):
   for root in ('piper','kitten'):
    r=D0[root][k];x=Z[root][r['key']]
    if H(x)!=r['sha']:raise ValueError('origin')
    y=np.pad(x.astype(float),(3200,3200));y=np.rint(y*min(1.,32100/max(1.,np.max(abs(y))))).astype(np.int16);raw[f'TRAIN|{pair}|{root}|clean']=y
   pair+=1
 if pair!=296 or any(H(raw[r['key']])!=r['pcm_sha']for r in rows):raise ValueError('TRAIN PCM')
 A=R/'v1319_lexical/assets/w2v';model_path=A/'model.safetensors';asset='8aa76ab2243c81747a1f832954586bc566090c83a0ac167df6f31f0fa917d74a';rev='22aad52d435eb6dbaf354bdad9b0da84ce7d6156'
 if sha(model_path)!=asset or J(A/'meta.json')['sha']!=rev:raise ValueError('teacher SHA')
 cache={};F=R/'v1327_context_diversity';j=J(F/'feature-receipt.json');a=F/'features.npz'
 if sha(a)!=j['archive_sha']or j['asset_sha']!=asset or j['revision']!=rev:raise ValueError('cache')
 Z=np.load(a)
 for r in j['rows']:
  if 'w2v_hidden6'not in r['feature_sha']:continue
  cache[r['pcm_sha']]=r
 # Freeze a balanced 120-pair subset, prioritize exact cached content rather than teacher scores.
 rng0=np.random.default_rng(1345001);pairs=list(rng0.permutation(296));by={i:[r for r in rows if r['pair']==i]for i in range(296)}
 pairs.sort(key=lambda i:-sum(r['pcm_sha']in cache for r in by[i]))
 selected=sorted(map(int,pairs[:120]));rows=[r for r in rows if r['pair']in selected]
 print('selected',len(rows),'cache',sum(r['pcm_sha']in cache for r in rows),flush=True)
 torch.set_num_threads(4);torch.set_num_interop_threads(1)
 m,info=Wav2Vec2ForCTC.from_pretrained(str(A),local_files_only=True,use_safetensors=True,output_loading_info=True,attn_implementation='eager')
 if info['missing_keys']!=['wav2vec2.masked_spec_embed']or any(info[k]for k in ('unexpected_keys','mismatched_keys')):raise ValueError('model load')
 m.eval().requires_grad_(False);m.config.apply_spec_augment=False;m.wav2vec2.masked_spec_embed.zero_();proc=Wav2Vec2Processor.from_pretrained(str(A),local_files_only=True)
 # Deterministic, label-independent orthogonal random projection. No held fit.
 rng=np.random.default_rng(1345);Q=np.linalg.qr(rng.standard_normal((768,64)))[0].astype(np.float32);np.save(P/'projection.npy',Q)
 original_layers=m.wav2vec2.encoder.layers
 def infer(y):
  x=proc(y.astype(np.float32)/32768,sampling_rate=16000,return_tensors='pt').input_values
  # Exact first-six forward after full-context parity check.
  with torch.inference_mode():
   return m.wav2vec2(x,output_hidden_states=True,return_dict=True).hidden_states[6][0].numpy().copy()
 def project(h):
  q=h@Q;q=q/np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1e-8);return q.astype(np.float32)
 # Validate truncated execution against full teacher hidden6 on two real synthetic PCMs.
 parity=[]
 for r in rows[:2]:
  y=raw[r['key']];m.wav2vec2.encoder.layers=original_layers;full=infer(y)
  m.wav2vec2.encoder.layers=torch.nn.ModuleList(list(original_layers[:6]));short=infer(y)
  err=float(np.max(abs(full-short)));parity.append(err)
  if err>1e-6:raise ValueError('truncated layer parity')
 print('layer6 parity',parity,flush=True)
 out={};rec=[];pref=[];n=0;st=time.monotonic()
 for i,r in enumerate(rows):
  k=r['key'];y=raw[k];c=cache.get(r['pcm_sha'])
  if c:
   h=Z[c['split']+':'+c['key']+'|w2v_hidden6']
   if H(h)!=c['feature_sha']['w2v_hidden6']:raise ValueError('cache tensor')
   src='cache'
  else:h=infer(y);src='actual';n+=1
  if h.shape!=((len(y)-400)//320+1,768)or not np.isfinite(h).all():raise ValueError('teacher shape')
  h2=project(h);out[k]=h2;rec.append(dict(key=k,pcm_sha=r['pcm_sha'],source=src,raw_tensor_sha=H(h),projected_sha=H(h2),samples=len(y),frames=len(h2)))
  if i%37==0:
   # Physical prefix at a middle frame's center + 40 ms; compare same historical frames.
   center=200+320*(len(h2)//2);end=center+640
   if end<len(y):
    q=project(infer(y[:end]));j0=len(h2)//2;k0=min(j0+1,len(q));u=h2[:k0];v=q[:k0]
    if k0>=5:
     sim=float(np.mean((u[-5:]*v[-5:]).sum(1)));rel=float(np.mean(np.abs(u[-5:]@u[-5:].T-v[-5:]@v[-5:].T)))
     pref.append(dict(key=k,prefix_samples=end,matched_frames=k0,point_cos_last5=sim,relation_mae_last5=rel))
  if (i+1)%32==0:
   np.savez_compressed(P/'teacher-checkpoint.npz',**out)
   (P/'teacher-checkpoint.json').write_text(json.dumps(dict(rows=rec,prefix_receipts=pref,actual_new=n,cache=len(rec)-n),indent=2)+'\n')
   print(i+1,n,round(time.monotonic()-st,1),flush=True)
 z=P/'teacher-projected.npz';np.savez_compressed(z,**out);(P/'teacher.json').write_text(json.dumps(dict(rows=rec,actual_new=n,cache=len(rows)-n,actual_prefix=len(pref),prefix_receipts=pref,model_sha=asset,revision=rev,selected_pairs=selected,layer6_full_truncated_parity=parity,projection_sha=sha(P/'projection.npy'),archive_sha=sha(z),manifest_sha=sha(B/'manifest.json')),indent=2)+'\n')
if __name__=='__main__':main()
