"""Frozen standalone phoneme observer, no lexical LM. Bounded independently balanced subset."""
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
def unique(seq,sub):return sum(seq[i:i+len(sub)]==sub for i in range(len(seq)-len(sub)+1))==1
with torch.inference_mode():
 for r in D['rows']:
  if r['source']!='606' or r['arm']not in ('legacy','text'):continue
  k=r['key'];x=Z[k];assert H(x)==r['pcm_sha'];v=x.astype(np.float32)/32768.;v=(v-v.mean())/np.sqrt(v.var()+1e-7)
  p=m(torch.tensor(v[None])).logits[0].log_softmax(-1).numpy();ids=p.argmax(-1);g=[];last=-1
  for a in ids:
   a=int(a)
   if a!=last and a!=blank:g.append(tokens[a])
   last=a
  pred=[norm.get(x,x)for x in g if x not in drop];exp=[[s.rstrip('012').lower()for s in q]for q in r['parts']];body=exp[1];f=F[r['family']]['phones'][1-r['role']];foil=[x.rstrip('012').lower()for x in f]
  post[k]=p;rows.append(dict(key=k,pred=pred,body_unique=unique(pred,body),foil_unique=unique(pred,foil),full_exact=pred==sum(exp,[]),pcm_sha=r['pcm_sha'],posterior_sha=H(p)))
  if len(rows)%8==0:print(len(rows),round(time.monotonic()-clock,1),flush=True)
assert len(rows)==96
np.savez_compressed(P/'phone-post.npz',**post);(P/'phone-receipt.json').write_text(json.dumps(dict(rows=rows,actual_examples=len(rows),archive_sha=sha(P/'phone-post.npz'),model_sha=sha(A/'model.safetensors'),scope='Full visible free collapsed TIMIT phone path, one official voice and two carriers across six lexical families, legacy and text arms, two noise conditions. Single-word counts allow body anywhere; separate complete phrase exact. Not equivalent to ASR lexical recognition.'),indent=2)+'\n')
