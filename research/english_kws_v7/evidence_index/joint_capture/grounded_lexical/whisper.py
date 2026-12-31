import json,hashlib,time
from pathlib import Path
import numpy as np,torch
from transformers import WhisperForConditionalGeneration,WhisperProcessor
from metrics import evidence
P=Path(__file__).resolve().parent;A=P.parent/'v1319_lexical/assets/whisper';J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
meta=J(A/'meta.json');assert meta['sha']=='87c7102498dcde7456f24cfd30239ca606ed9063' and sha(A/'model.safetensors')=='db59695928ded6043adaef491a53ef4e12da9611184d77c53baa691a60b958ad'
torch.set_num_threads(4);torch.set_num_interop_threads(1);m,info=WhisperForConditionalGeneration.from_pretrained(str(A),local_files_only=True,use_safetensors=True,output_loading_info=True,attn_implementation='sdpa');assert not any(info[k]for k in ('missing_keys','unexpected_keys','mismatched_keys'));m.eval().requires_grad_(False);pr=WhisperProcessor.from_pretrained(str(A),local_files_only=True)
D=J(P/'board.json');Z=np.load(P/'audio.npz');assert sha(P/'audio.npz')==D['archive_sha'];rows=[];post={};clock=time.monotonic()
with torch.inference_mode():
 for i in range(0,len(D['rows']),8):
  rr=D['rows'][i:i+8];x=[Z[r['key']]for r in rr];assert all(H(a)==r['pcm_sha']for a,r in zip(x,rr));d=pr.feature_extractor([a.astype(np.float32)/32768 for a in x],sampling_rate=16000,return_tensors='pt',return_attention_mask=True)
  q=m.generate(d.input_features,attention_mask=d.attention_mask,do_sample=False,num_beams=1,max_new_tokens=24,return_timestamps=False,return_dict_in_generate=True,output_scores=False)
  seq=q.sequences.numpy();text=pr.batch_decode(seq,skip_special_tokens=True)
  for n,(r,t)in enumerate(zip(rr,text)):
   k=r['key'];ids=seq[n];post[k]=ids;rows.append(dict(key=k,decoded=t,**evidence(t,r['expected'],r['foil']),token_sha=H(ids),pcm_sha=r['pcm_sha']))
  if i%32==0:print(len(rows),round(time.monotonic()-clock,1),flush=True)
np.savez_compressed(P/'whisper-tokens.npz',**post);(P/'whisper-receipt.json').write_text(json.dumps(dict(rows=rows,actual_examples=len(rows),archive_sha=sha(P/'whisper-tokens.npz'),model_sha=sha(A/'model.safetensors'),scope='Full visible free greedy tiny.en; no prompt, no prior context, no fit, token sequences saved. Not streaming; no teacher-forced scoring.'),indent=2)+'\n')
