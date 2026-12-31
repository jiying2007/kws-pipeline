import json,hashlib,time
from pathlib import Path
import numpy as np,torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
from metrics import evidence,free_word_spans,located
P=Path(__file__).resolve().parent;A=P.parent/'v1319_lexical/assets/w2v';J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
meta=J(A/'meta.json');assert meta['sha']=='22aad52d435eb6dbaf354bdad9b0da84ce7d6156'and sha(A/'model.safetensors')=='8aa76ab2243c81747a1f832954586bc566090c83a0ac167df6f31f0fa917d74a'
torch.set_num_threads(3);torch.set_num_interop_threads(1);m,info=Wav2Vec2ForCTC.from_pretrained(str(A),local_files_only=True,use_safetensors=True,output_loading_info=True,attn_implementation='eager');assert info['missing_keys']==['wav2vec2.masked_spec_embed'] and not any(info[k]for k in ('unexpected_keys','mismatched_keys'));m.eval().requires_grad_(False);m.config.apply_spec_augment=False;m.wav2vec2.masked_spec_embed.zero_();pr=Wav2Vec2Processor.from_pretrained(str(A),local_files_only=True)
blank=m.config.pad_token_id;assert blank==pr.tokenizer.pad_token_id
D=J(P/'board.json');Z=np.load(P/'audio.npz');assert sha(P/'audio.npz')==D['archive_sha'];rows=[];post={};clock=time.monotonic()
def score(lp,text):
 ids=pr.tokenizer(text.upper(),add_special_tokens=False).input_ids
 assert len(ids)>0 and blank not in ids and pr.tokenizer.unk_token_id not in ids
 l=torch.tensor([len(lp)]);t=torch.tensor([len(ids)])
 return -float(torch.nn.functional.ctc_loss(torch.tensor(lp[:,None,:]),torch.tensor(ids),l,t,blank=blank,reduction='sum',zero_infinity=False))
with torch.inference_mode():
 for r in D['rows']:
  k=r['key'];x=Z[k];assert H(x)==r['pcm_sha']
  inp=pr(x.astype(np.float32)/32768,sampling_rate=16000,return_tensors='pt').input_values
  l=m(inp).logits[0].log_softmax(-1).numpy()
  if not rows:
   m.wav2vec2.masked_spec_embed.fill_(123.);l2=m(inp).logits[0].log_softmax(-1).numpy();assert np.array_equal(l,l2);m.wav2vec2.masked_spec_embed.zero_()
  p=pr.decode(l.argmax(-1).tolist());u=score(l,r['expected']);v=score(l,r['foil']);assert np.isfinite([u,v]).all()
  tokens={v:k for k,v in pr.tokenizer.get_vocab().items()};spans=free_word_spans(l.argmax(-1),tokens,blank)
  post[k]=l;rows.append(dict(key=k,decoded=p,free_spans=spans,located=located(spans,r['body'],r['body_interval']),score=u,foil_score=v,relative=u>v,**evidence(p,r['expected'],r['foil']),logit_sha=H(l),pcm_sha=r['pcm_sha']))
  if len(rows)%32==0:print(len(rows),round(time.monotonic()-clock,1),flush=True)
np.savez_compressed(P/'w2v-post.npz',**post);(P/'w2v-receipt.json').write_text(json.dumps(dict(rows=rows,actual_examples=len(rows),archive_sha=sha(P/'w2v-post.npz'),model_sha=sha(A/'model.safetensors'),missing_eval_only_parameter='masked_spec_embed absent publisher checkpoint; spec augmentation disabled and zero vs123 exact output parity first item',scope='Full visible free greedy CTC and same-utterance exact sequence paired paths; no LM, no prompt, no fit. Free decoded word support uses approximate 320-sample stride and 400-sample RF, not causal or physical word truth. Masked-arm identities are residual association, not correct recognition.'),indent=2)+'\n')
