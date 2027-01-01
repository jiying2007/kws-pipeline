"""Post-training frozen teacher representation diagnostic on newly rendered CHECK.
No training, no threshold selection. Same clean teacher reference across clean/noisy student."""
import json,sys,collections
from pathlib import Path
import numpy as np,torch
from torch import nn
from local_model import Local
from distill import clock_indices,point,relation
from train import sha,H
P=Path(__file__).resolve().parent;R=P.parent;J=lambda p:json.loads(p.read_text())
def main():
 from transformers import Wav2Vec2ForCTC,Wav2Vec2Processor
 torch.set_num_threads(3);torch.set_num_interop_threads(1)
 d=J(P/'manifest.json');t=J(P/'teacher.json');a=P/'check-audio.npz';f=P/'features.npz';Z=np.load(a);X=np.load(f)
 if sha(a)!=d['check_audio_sha']or sha(f)!=d['feature_sha']or sha(P/'projection.npy')!=t['projection_sha']:raise ValueError('archive')
 Q=np.load(P/'projection.npy');A=R/'v1319_lexical/assets/w2v'
 if sha(A/'model.safetensors')!=t['model_sha']:raise ValueError('teacher SHA')
 G,info=Wav2Vec2ForCTC.from_pretrained(str(A),local_files_only=True,use_safetensors=True,output_loading_info=True,attn_implementation='eager')
 if info['missing_keys']!=['wav2vec2.masked_spec_embed']or any(info[k]for k in ('unexpected_keys','mismatched_keys')):raise ValueError('model')
 G.eval().requires_grad_(False);G.config.apply_spec_augment=False;G.wav2vec2.masked_spec_embed.zero_();G.wav2vec2.encoder.layers=nn.ModuleList(list(G.wav2vec2.encoder.layers[:6]));proc=Wav2Vec2Processor.from_pretrained(str(A),local_files_only=True)
 models={}
 for arm in ('baseline','point','relation'):
  v=J(P/(arm+'-fit.json'));m=Local(64).eval();p=nn.Linear(64,64,bias=False).eval();fp=P/(arm+'-model.pt');pp=P/(arm+'-projector.pt')
  if sha(fp)!=v['sha'] or sha(pp)!=v['projector_sha']:raise ValueError('student SHA')
  m.load_state_dict(torch.load(fp,weights_only=True));p.load_state_dict(torch.load(pp,weights_only=True));models[arm]=(m,p,np.array(v['mean'],np.float32),np.array(v['std'],np.float32))
 rows={r['key']:r for r in d['rows']if r['split']=='CHECK'};clean=[r for r in rows.values()if r['condition']=='clean'and r['carrier']==0]
 if len(clean)!=48:raise ValueError('fixed selection')
 out=collections.defaultdict(lambda:collections.defaultdict(list));receipt=[]
 with torch.inference_mode():
  for r in clean:
   k=r['key'];y=Z[k]
   if H(y)!=r['pcm_sha']:raise ValueError('PCM')
   x=proc(y.astype(np.float32)/32768,sampling_rate=16000,return_tensors='pt').input_values
   h=G.wav2vec2(x,output_hidden_states=True,return_dict=True).hidden_states[6][0].numpy()@Q;h=h/np.maximum(np.linalg.norm(h,axis=1,keepdims=True),1e-8)
   for cond in ('clean','white5'):
    kk=k.rsplit('|',1)[0]+'|'+cond;f=X[kk]
    if H(f)!=rows[kk]['feature_sha']:raise ValueError('features')
    ix,v=clock_indices(len(h),len(f),len(y));ix=np.clip(ix,0,len(f)-1);vt=torch.from_numpy(v)[None];target=torch.from_numpy(h)[None]
    for arm,(m,p,mu,sd)in models.items():
     _,z=m(torch.tensor((f-mu)/sd)[None],True);z=p(z[:,ix]);cos=1-float(point(z,target,vt));rel=float(relation(z,target,vt));g=out[arm+'|'+r['root']+'|'+cond];g['cos'].append(cos);g['relation_mse'].append(rel);receipt.append(dict(key=kk,arm=arm,teacher_pcm_sha=r['pcm_sha'],cos=cos,rel=rel,frames=int(v.sum())))
   if len(receipt)%72==0:print(len(receipt),flush=True)
 result={k:dict(rows=len(v['cos']),mean_cos=float(np.mean(v['cos'])),mean_relation_mse=float(np.mean(v['relation_mse'])))for k,v in out.items()}
 (P/'feature-aggregate.json').write_text(json.dumps(dict(scope='post-training independent new CHECK clean teacher embeddings, students clean/noisy; untrained baseline projection, diagnostic only',actual_teachers=len(clean),student_views=len(receipt),groups=result),indent=2)+'\n');(P/'feature-receipt.json').write_text(json.dumps(receipt,separators=(',',':'))+'\n')
if __name__=='__main__':main()
