"""Independent Wav2Vec2 TIMIT-base checkpoint, free path local unique triplet anchor."""
import json,hashlib,time
from pathlib import Path
import numpy as np,torch
print("torch imported",torch.__version__,flush=True)
from transformers import Wav2Vec2ForCTC,Wav2Vec2Config
print("transformers imported",flush=True)
from safetensors.torch import load_file
P=Path(__file__).resolve().parent;A=P.parent/'v1277_joint/timit';J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
meta=J(A.parent/'timit-meta.json');assert meta['sha']=='82740019cfe43e6f3e1103f9bf8be6ed232f05a5'and meta['cardData']['license']=='apache-2.0'
assert sha(A/'model.safetensors')=='1a75f424f914ec186123d4825540a3a169bc83d3226cd84cf9deb424dffaaff8'
torch.set_num_threads(2);torch.set_num_interop_threads(1);cfg=Wav2Vec2Config.from_json_file(str(A/'config.json'));m,info=Wav2Vec2ForCTC.from_pretrained(str(A),local_files_only=True,use_safetensors=True,output_loading_info=True,attn_implementation='eager');assert not any(info[k]for k in ('missing_keys','unexpected_keys','mismatched_keys'));m.eval().requires_grad_(False);print('strict model loaded',flush=True)
vocab=J(A/'vocab.json');extra=J(A/'added_tokens.json');assert extra=={'</s>':55,'<s>':54};vocab.update(extra);tokens={v:k for k,v in vocab.items()};blank=vocab['[PAD]'];assert cfg.pad_token_id==blank and cfg.vocab_size==len(vocab) and set(tokens)==set(range(cfg.vocab_size))
D=J(P/'board.json');Z=np.load(P/'full.npz');assert sha(P/'full.npz')==D['full_sha']
drop={'bcl','dcl','gcl','kcl','pcl','tcl','h#','pau','epi','|'};norm={'ax':'ah','ax-h':'ah','axr':'er','ix':'ih','el':'l','em':'m','en':'n','eng':'ng','nx':'n','ux':'uw','hv':'hh'}
out=[];post={};clock=time.monotonic()
with torch.inference_mode():
 for r in D['rows']:
  if r['condition']=='10dB' or r['carrier']!=0 or r['source'].split('-')[-1] not in ('edith','eleanor','602','604'):continue
  k=r['key'];x=Z[k];assert H(x)==r['pcm_sha'];v=x.astype(np.float32)/32768.
  # full physically received, retrospective; processor's mean/variance normalization
  if J(A/'preprocessor_config.json').get('do_normalize',True):v=(v-v.mean())/np.sqrt(v.var()+1e-7)
  p=m(torch.tensor(v[None])).logits[0].log_softmax(-1).numpy();ids=p.argmax(-1);g=[];last=-1
  for i,a in enumerate(ids):
   a=int(a)
   if a!=last:
    if a!=blank:g.append([tokens[a],i,i+1])
   elif a!=blank:g[-1][2]=i+1
   last=a
  g=[(norm.get(x,x),s,e)for x,s,e in g if x not in drop];expected=[p.rstrip('012').lower()for p in r['phones']];t=r['critical'];assert 0<t<len(expected)-1;trip=expected[t-1:t+2];pred=[q[0]for q in g];hits=[i+1 for i in range(len(pred)-2)if pred[i:i+3]==trip];anchor=None
  if len(hits)==1:
   _,s,e=g[hits[0]];anchor=int((s+e-1)*160+200)
  post[k]=p;out.append(dict(key=k,origin=r['origin'],root=r['root'],condition=r['condition'],contrast=r['contrast'],role=r['role'],anchor=anchor,expected=expected,pred=pred,triplet=trip,triplet_count=len(hits),pcm_sha=r['pcm_sha'],posterior_sha=H(p)))
  if len(out)%4==0:print(len(out),sum(r['anchor']is not None for r in out),round(time.monotonic()-clock,1),flush=True)
np.savez_compressed(P/'strong-observer-post.npz',**post);(P/'strong-observer-receipt.json').write_text(json.dumps(dict(rows=out,model_sha=sha(A/'model.safetensors'),source_revision=meta['sha'],actual_examples=len(out),archive_sha=sha(P/'strong-observer-post.npz'),scope='Previously pinned TIMIT-large; subset 48 sources x clean/noise across all 12 families, one voice per root, one carrier; free collapsed path, fixed predictable simplification, unique expected 3-phone neighborhood; no forced alignment and no timing fit, full visible retrospective, not truth'),indent=2)+'\n')
