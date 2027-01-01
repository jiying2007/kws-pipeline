"""Use exact-pcm-matched offline teacher cache, otherwise actual frozen encoder.
No CHECK teacher input. Synthetic training only."""
import sys,json,hashlib
from pathlib import Path
import numpy as np,torch
P=Path(__file__).resolve().parent;R=P.parent
def key(r):return json.dumps([r["parts"],r["body"],r["family"],r.get("carrier"),r.get("role"),r.get("onset")])
def H(x):return hashlib.sha256(x.tobytes()).hexdigest()
def sha(p):return hashlib.file_digest(p.open("rb"),"sha256").hexdigest()
J=lambda x:json.loads(x.read_text())
def main():
 from transformers import Wav2Vec2ForCTC
 B=R/'v1340_crossroot_local';d=J(B/'manifest.json');train=[r for r in d['rows']if r['split']=='TRAIN'and r['condition']=='clean']
 lookup={};raw={};pair=0
 for folder in ('v1326_broad_phone','v1327_context_diversity','v1335_juncture','v1336_causal_aux'):
  D={};Z={}
  for root in ('piper','kitten'):
   f=R/folder; j=J(f/(root+'-renders.json'));a=f/(root+'-renders.npz')
   if sha(a)!=j['archive_sha']:raise ValueError('archive')
   D[root]={key(r):r for r in j['rows']if r['source']!='kitten-eleanor'};Z[root]=np.load(a)
  for k in sorted(D['kitten']):
   for root in ('piper','kitten'):
    r=D[root][k];x=Z[root][r['key']]
    if H(x)!=r['sha']:raise ValueError('origin')
    y=np.pad(x.astype(float),(3200,3200));y=np.rint(y*min(1.,32100/max(1.,np.max(abs(y))))).astype(np.int16)
    kk=f'TRAIN|{pair}|{root}|clean';raw[kk]=y;lookup[kk]=r['body_index']
   pair+=1
 if pair!=296 or any(H(raw[r['key']])!=r['pcm_sha']for r in train):raise ValueError('TRAIN PCM')
 cache={}
 for folder in ('v1335_juncture','v1336_causal_aux'):
  f=R/folder;j=J(f/'timit-receipt.json');a=f/'timit-post.npz'
  if sha(a)!=j['archive_sha'] or j['model_sha']!='1a75f424f914ec186123d4825540a3a169bc83d3226cd84cf9deb424dffaaff8':raise ValueError('teacher cache')
  z=np.load(a)
  for r in j['rows']:
   if r['condition']!='clean':continue
   q=z[r['key']]
   if H(q)!=r['posterior_sha']:raise ValueError('teacher posterior')
   cache[r['pcm_sha']]=(q,folder,r['key'])
 pairrows={i:[r for r in train if r['pair']==i]for i in range(296)}
 rng=np.random.default_rng(1342);order=list(rng.permutation(296))
 # Freeze content selection using cached SHA availability only, not teacher scores.
 order.sort(key=lambda i:-sum(r['pcm_sha']in cache for r in pairrows[i]))
 selected=sorted(map(int,order[:64]));rows=[r for r in train if r['pair']in selected]
 t=R/'v1277_joint/timit';mp=t/'model.safetensors'
 if sha(mp)!='1a75f424f914ec186123d4825540a3a169bc83d3226cd84cf9deb424dffaaff8':raise ValueError('teacher SHA')
 torch.set_num_threads(4);torch.set_num_interop_threads(1)
 G,info=Wav2Vec2ForCTC.from_pretrained(str(t),local_files_only=True,use_safetensors=True,output_loading_info=True,attn_implementation='eager')
 if any(info[k]for k in ('missing_keys','unexpected_keys','mismatched_keys')):raise ValueError('teacher load')
 G.eval().requires_grad_(False);out={};receipts=[];n=0
 with torch.inference_mode():
  for r in rows:
   k=r['key'];x=raw[k];old=cache.get(r['pcm_sha'])
   if old is None:
    u=x.astype(np.float32)/32768.;u=(u-u.mean())/np.sqrt(u.var()+1e-7);q=G(torch.tensor(u[None])).logits[0].log_softmax(-1).numpy();src='new';loc=None;n+=1
   else:q,src,loc=old
   out[k]=q;receipts.append(dict(key=k,source=src,source_key=loc,pcm_sha=r['pcm_sha'],post_sha=H(q),body_index=lookup[k]))
   if len(receipts)%16==0:print(len(receipts),n,flush=True)
 a=P/'teacher-post.npz';np.savez_compressed(a,**out);(P/'teacher.json').write_text(json.dumps(dict(selected_pairs=selected,actual_new=n,cache=len(rows)-n,teacher_sha=sha(mp),posterior_archive_sha=sha(a),train_manifest_sha=sha(B/'manifest.json'),rows=receipts),indent=2)+'\n')
if __name__=='__main__':main()
