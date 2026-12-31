"""Bounded third independent phone observer; free collapsed body localization."""
import json,hashlib,time
from pathlib import Path
import numpy as np,torch
from transformers import Wav2Vec2ForCTC,Wav2Vec2Config
P=Path(__file__).resolve().parent;A=P.parent/'v1277_joint/timit';J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
meta=J(A.parent/'timit-meta.json');assert meta['sha']=='82740019cfe43e6f3e1103f9bf8be6ed232f05a5'and sha(A/'model.safetensors')=='1a75f424f914ec186123d4825540a3a169bc83d3226cd84cf9deb424dffaaff8'
torch.set_num_threads(2);torch.set_num_interop_threads(1);cfg=Wav2Vec2Config.from_json_file(str(A/'config.json'));m,info=Wav2Vec2ForCTC.from_pretrained(str(A),local_files_only=True,use_safetensors=True,output_loading_info=True,attn_implementation='eager');assert not any(info[k]for k in ('missing_keys','unexpected_keys','mismatched_keys'));m.eval().requires_grad_(False)
vocab=J(A/'vocab.json');extra=J(A/'added_tokens.json');assert extra=={'</s>':55,'<s>':54};vocab.update(extra);tokens={v:k for k,v in vocab.items()};blank=vocab['[PAD]'];assert cfg.pad_token_id==blank and cfg.vocab_size==len(vocab)
D=J(P/'board.json');Z=np.load(P/'audio.npz');assert sha(P/'audio.npz')==D['archive_sha'];F=J(P/'design.json')['families'];drop={'bcl','dcl','gcl','kcl','pcl','tcl','h#','pau','epi','|'};norm={'ax':'ah','ax-h':'ah','axr':'er','ix':'ih','el':'l','em':'m','en':'n','eng':'ng','nx':'n','ux':'uw','hv':'hh'}
rows=[];post={};clock=time.monotonic()
def matches(seq,q):return [i for i in range(len(seq)-len(q)+1)if seq[i:i+len(q)]==q]
with torch.inference_mode():
 for r in D['rows']:
  if not r['selected_for_mask'] or (r['arm']!='original' and r['condition']!='clean'):continue
  k=r['key'];x=Z[k];assert H(x)==r['pcm_sha'];v=x.astype(np.float32)/32768.;v=(v-v.mean())/np.sqrt(v.var()+1e-7)
  p=m(torch.tensor(v[None])).logits[0].log_softmax(-1).numpy();ids=p.argmax(-1);g=[];last=-1
  for i,a in enumerate(ids):
   a=int(a)
   if a!=last and a!=blank:g.append([tokens[a],i,i+1])
   elif a==last and a!=blank:g[-1][2]=i+1
   last=a
  g=[(norm.get(x,x),s,e)for x,s,e in g if x not in drop];pred=[x[0]for x in g];exp=[[s.rstrip('012').lower()for s in q]for q in r['parts']];body=exp[r['body_index']];foil=[x.rstrip('012').lower()for x in F[r['family']]['phones'][1-r['role']]]
  a,b=matches(pred,body),matches(pred,foil);span=None;loc=False
  if len(a)==1:
   j=a[0];span=[g[j][1]*320,(g[j+len(body)-1][2]-1)*320+400];x,y=r['body_interval'];s,e=span;loc=max(0,min(e,y)-max(s,x))/max(1,min(e-s,y-x))>=.5 and x-320<=(s+e)/2<=y+320
  post[k]=p;rows.append(dict(key=k,pred=pred,body_unique=len(a)==1 and not b,foil_unique=len(b)==1 and not a,full_exact=pred==sum(exp,[]),body_span=span,located=loc,pcm_sha=r['pcm_sha'],posterior_sha=H(p)))
  if len(rows)%8==0:print(len(rows),round(time.monotonic()-clock,1),flush=True)
np.savez_compressed(P/'phone-post.npz',**post);(P/'phone-receipt.json').write_text(json.dumps(dict(rows=rows,actual_examples=len(rows),archive_sha=sha(P/'phone-post.npz'),model_sha=sha(A/'model.safetensors'),scope='One voice per engine, selected carrier, all original clean/5dB and available mask/sham clean. Independent free collapsed phone sequence; expected CMU body and foil may differ from official Piper G2P conventions. Alignment agreement is approximate, not acoustic truth.'),indent=2)+'\n')
