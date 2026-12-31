"""Frozen W2V feature extraction. All current rows exposed; no estimate of real-time latency."""
import json,hashlib,time,sys
from pathlib import Path
import numpy as np,torch
from transformers import Wav2Vec2ForCTC,Wav2Vec2Processor
P=Path(__file__).resolve().parent; R=P.parent
sys.path.insert(0,str(R/'v1321_sequence'))
from student import features
J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
def main():
 torch.set_num_threads(4);torch.set_num_interop_threads(1)
 A=R/'v1319_lexical/assets/w2v';assert J(A/'meta.json')['sha']=='22aad52d435eb6dbaf354bdad9b0da84ce7d6156'
 assert sha(A/'model.safetensors')=='8aa76ab2243c81747a1f832954586bc566090c83a0ac167df6f31f0fa917d74a'
 m,info=Wav2Vec2ForCTC.from_pretrained(str(A),local_files_only=True,use_safetensors=True,output_loading_info=True,attn_implementation='eager')
 assert info['missing_keys']==['wav2vec2.masked_spec_embed'] and not any(info[k]for k in ('unexpected_keys','mismatched_keys'))
 m.eval().requires_grad_(False);m.config.apply_spec_augment=False;m.wav2vec2.masked_spec_embed.zero_()
 proc=Wav2Vec2Processor.from_pretrained(str(A),local_files_only=True)
 rows=[];cache={};begin=time.monotonic()
 for split,folder in [('new','v1327_context_diversity'),('prior_broad','v1326_broad_phone')]:
  B=J(R/folder/'board.json');Z=np.load(R/folder/'audio.npz');assert sha(R/folder/'audio.npz')==B['archive_sha']
  rs=[r for r in B['rows']if r['arm']=='original'and (split=='new' or r['split']=='broad')]
  assert len(rs)==(464 if split=='new'else 144)
  for r in rs:
   k=r['key'];x=Z[k];assert H(x)==r['pcm_sha']
   inp=proc(x.astype(np.float32)/32768,sampling_rate=16000,return_tensors='pt').input_values
   with torch.inference_mode():
    out=m.wav2vec2(inp,output_hidden_states=True,return_dict=True)
    h=out.hidden_states;t=400+320*np.arange((len(x)-400)//320+1)
    assert len(t)==h[0].shape[1]==(len(x)-400)//320+1
    assert np.array_equal(t,400+320*np.arange(len(t)))
    items={**{f'w2v_hidden{i}':h[i][0].numpy().copy()for i in ((6,12)if split=='new'else(6,))}}
    if not rows:
     # Published checkpoint missing training-only parameter: verify inactive.
     m.wav2vec2.masked_spec_embed.fill_(123.)
     h2=m.wav2vec2(inp,output_hidden_states=True,return_dict=True).hidden_states
     assert all(np.array_equal(h[i].numpy(),h2[i].numpy())for i in ((6,12)if split=='new'else(6,)))
     m.wav2vec2.masked_spec_embed.zero_()
   s=f'{split}:{k}'
   for arm,a in items.items():
    assert a.shape==(len(t),40 if arm=='mel40'else 768)and np.isfinite(a).all()
    cache[s+'|'+arm]=a
   rows.append(dict(split=split,key=k,frames=len(t),pcm_sha=H(x),feature_sha={n:H(a)for n,a in items.items()}))
   if len(rows)%32==0:print('features',len(rows),round(time.monotonic()-begin,1),flush=True)
 np.savez(P/'features.npz',**cache)
 (P/'feature-receipt.json').write_text(json.dumps(dict(rows=rows,archive_sha=sha(P/'features.npz'),actual=len(rows),asset_sha=sha(A/'model.safetensors'),revision='22aad52d435eb6dbaf354bdad9b0da84ce7d6156',scope='Full utterance physical PCM, no batch padding, W2V offline contextual and normalization. Conv grid not actual streaming release.'),indent=2)+'\n')
if __name__=='__main__':main()
