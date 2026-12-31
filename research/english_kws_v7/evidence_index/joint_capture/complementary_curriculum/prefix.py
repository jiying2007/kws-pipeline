"""Small exposed diagnostic: rerun offline teacher/readouts on physical prefixes, no future PCM given.
Physical release time is input frontier, NOT on-device compute latency or true boundary.
"""
import json,hashlib,sys,collections
from pathlib import Path
import numpy as np,torch
from torch import nn
from transformers import Wav2Vec2ForCTC,Wav2Vec2Processor
P=Path(__file__).resolve().parent;R=P.parent;sys.path.append(str(R/'v1321_sequence'))
from student import collapse,sequence_matches
J=lambda p:json.load(open(p));H=lambda a:hashlib.sha256(a.tobytes()).hexdigest();sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def main():
 torch.set_num_threads(4);torch.set_num_interop_threads(1)
 A=R/'v1319_lexical/assets/w2v';assert sha(A/'model.safetensors')=='8aa76ab2243c81747a1f832954586bc566090c83a0ac167df6f31f0fa917d74a'
 m,info=Wav2Vec2ForCTC.from_pretrained(str(A),local_files_only=True,use_safetensors=True,output_loading_info=True,attn_implementation='eager');assert info['missing_keys']==['wav2vec2.masked_spec_embed']and not any(info[k]for k in ('unexpected_keys','mismatched_keys'));m.eval().requires_grad_(False);m.config.apply_spec_augment=False;m.wav2vec2.masked_spec_embed.zero_()
 proc=Wav2Vec2Processor.from_pretrained(str(A),local_files_only=True);b=J(P/'board.json');z=np.load(P/'audio.npz');assert sha(P/'audio.npz')==b['archive_sha']
 rec=J(P/'receipt.json')['results'];heads={}
 for label,r in rec.items():
  c=P/(label+'-model.pt');assert sha(c)==r['model_sha'];q=torch.load(c,weights_only=False);h=nn.Linear(len(q['mu']),len(q['vocab']));h.load_state_dict(q['state']);h.eval();heads[label]=(h,q)
 vocab=next(iter(heads.values()))[1]['vocab'];ix={x:i for i,x in enumerate(vocab)};path=lambda p:[ix[x.rstrip('012')]for x in p]
 f=J(P/'design.json')['families'];queries=[path(q)for a in f if a['split']=='held'for q in a['phones']]
 rr=[r for r in b['rows']if r['split']=='held'and r['family']in (5,6)and r['carrier']==0 and r['source']in ('kitten-eleanor','piper-610')];assert len(rr)==16
 releases=[];out=[];post={}
 for r in rr:
  x=z[r['key']];assert H(x)==r['pcm_sha'];body=path(r['parts'][r['body_index']]);foil=path(f[r['family']]['phones'][1-r['role']]);end=r['body_interval'][1]
  # Each physical prefix is unique; cap at full received length when insufficient suffix.
  times=sorted(set(min(len(x),end+d)for d in (-2560,0,2560,5120,7680)))
  for t in times:
   assert t>=400
   xp=x[:t];inp=proc(xp.astype(np.float32)/32768,sampling_rate=16000,return_tensors='pt').input_values
   with torch.inference_mode():
    hs=m.wav2vec2(inp,output_hidden_states=True,return_dict=True).hidden_states
    for label,(h,c) in heads.items():
     i=6 if 'hidden6'in label else 12;v=hs[i][0].numpy();p=h(torch.from_numpy((v-c['mu'])/c['sd'])).log_softmax(-1).numpy();pp=collapse(p.argmax(1));own=sequence_matches(pp,body);other=sequence_matches(pp,foil);foreign=sum(len(sequence_matches(pp,q))for q in queries if q!=body)
     out.append(dict(key=r['key'],family=r['family'],role=r['role'],root=r['root'],condition=r['condition'],pair=r['pair'],label=label,release=int(t),offset_ms=(t-end)/16,unique=len(own)==1 and not other,foreign=foreign,post_sha=H(p)))
     post[label+'|'+r['key']+'|'+str(t)]=p
   releases.append(dict(key=r['key'],release=t,prefix_sha=H(xp)))
  print('prefix',r['key'],len(releases),flush=True)
 groups=collections.defaultdict(list)
 for r in out:groups[r['label'],r['condition'],r['key']].append(r)
 per=[]
 for (label,cond,k),rs in groups.items():
  rr=sorted(rs,key=lambda r:r['release']);postend=[r for r in rr if r['offset_ms']>=0]
  hit=[r for r in postend if r['unique']];stable=[r for i,r in enumerate(postend)if all(x['unique']for x in postend[i:])]
  per.append(dict(label=label,condition=cond,key=k,family=rr[0]['family'],pair=rr[0]['pair'],any_by500=bool(hit),stable_by500=bool(stable),before_nominal=any(r['unique']for r in rr if r['offset_ms']<0),foreign_any=any(r['foreign']for r in rr),first_ms=None if not hit else hit[0]['offset_ms'],stable_first_ms=None if not stable else stable[0]['offset_ms'],last_observed_ms=rr[-1]['offset_ms']))
 agg={}
 for label in heads:
  for cond in ('clean','5dB'):
   rs=[r for r in per if r['label']==label and r['condition']==cond];assert len(rs)==8
   agg[label+'|'+cond]=dict(n=len(rs),**{k:sum(r[k]for r in rs)for k in ('any_by500','stable_by500','before_nominal','foreign_any')},complete_stable_pairs=sum(all(r['stable_by500']for r in rs if r['pair']==i)for i in {r['pair']for r in rs}),last_observed_min_ms=min(r['last_observed_ms']for r in rs))
 np.savez_compressed(P/'prefix-post.npz',**post)
 (P/'prefix-receipt.json').write_text(json.dumps(dict(scope='Exposed 16 conditions, ordinary words selected tail-supported families 5/6, frozen all heads, common PCM physical prefixes. Nominal end proxy; first/stable at sampled release frontier, not device compute latency or continuous FAR. Shorter suffix may cap release.',releases=releases,rows=out,per=per,aggregate=agg),indent=2)+'\n')
 (P/'prefix-aggregate.json').write_text(json.dumps(dict(scope='Exposed physical-prefix replay, no future PCM, no true word boundary or real-time implementation.',actual_encoder_forwards=len(releases),actual_head_inferences=len(out),aggregate=agg),indent=2)+'\n')
 print(agg,flush=True)
if __name__=='__main__':main()
