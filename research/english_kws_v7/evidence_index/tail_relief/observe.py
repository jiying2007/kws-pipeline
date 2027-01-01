"""Independent locked TIMIT observer, actual default/fixed waveform normalization."""
import json,sys,time,hashlib,collections
from pathlib import Path
import numpy as np,torch
from scipy.special import logsumexp
P=Path(__file__).resolve().parent;R=P.parent;V=R/'v1333_boundary_guard';PRE=R/'v1277_joint';sys.path.insert(0,str(PRE));from timit_contract import variants
sys.path.insert(0,str(V));from phone_observer import ctc
J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
def main():
 from transformers import Wav2Vec2ForCTC
 D=J(P/'board.json');f=P/'audio.npz';assert sha(f)==D['archive_sha'];A=np.load(f);des=J(V/'design.json');voc=J(PRE/'timit/vocab.json');assert voc['[PAD]']==53
 words={r['body']:r['parts'][r['body_index']]for r in des['rows']};ext={q:w for f in des['families']for q,w in f['extensions'].items()};paths={w:variants(words[w],voc)[0]for w in list(ext)+list(ext.values())};assert all(set(paths[q]).isdisjoint(paths[w])for q,w in ext.items())
 mpath=PRE/'timit/model.safetensors';assert sha(mpath)=='1a75f424f914ec186123d4825540a3a169bc83d3226cd84cf9deb424dffaaff8'
 torch.set_num_threads(3);torch.set_num_interop_threads(1);G,info=Wav2Vec2ForCTC.from_pretrained(str(PRE/'timit'),local_files_only=True,use_safetensors=True,output_loading_info=True,attn_implementation='eager');assert not any(info[k]for k in ('missing_keys','unexpected_keys','mismatched_keys'));G.eval().requires_grad_(False)
 cached={};meta={}
 for s in ('CAL','CHECK'):
  f=V/(s+'-phone-post.npz');d=J(V/(s+'-phone-receipt.json'));assert sha(f)==d['archive_sha'];cached[s]=np.load(f);meta[s]={r['key']:r for r in d['rows']}
 out=[];cache={};calls=0;paths_count=0;st=time.monotonic()
 with torch.inference_mode():
  for r in D['rows']:
   pcm=A[r['key']];assert H(pcm)==r['pcm_sha'];white=A[r['split']+'|'+r['oldkey']+'|white5'].astype(np.float32)/32768.;x=pcm.astype(np.float32)/32768.;stats=lambda v:(float(v.mean()),float(np.sqrt(v.var()+1e-7)))
   if r['arm']=='white5':
    z=cached[r['split']][r['oldkey']];assert H(z)==meta[r['split']][r['oldkey']]['posterior_sha'];zs=[('default',z,stats(x)),('fixed',z,stats(white))]
   else:
    zs=[]
    for name,v in [('default',x),('fixed',white)]:
     mu,sd=stats(v);y=(x-np.float32(mu))/np.float32(sd);z=G(torch.tensor(y[None])).logits[0].log_softmax(-1).numpy();calls+=1;zs.append((name,z,(mu,sd)));cache[r['key']+'|'+name]=z
   q=r['query'];w=ext[q];a,b=r['physical_window']
   for name,z,(mu,sd) in zs:
    centers=200+320*np.arange(len(z));p=z[(centers>=a)&(centers<b)];scores=[float(logsumexp([ctc(p,t)for t in paths[o]]))for o in (q,w)];paths_count+=len(paths[q])+len(paths[w]);margin=scores[0]-scores[1]if all(np.isfinite(v)for v in scores)else None
    out.append(dict(r,normalization=name,mean=mu,scale=sd,margin=margin,base_mass=scores[0]if np.isfinite(scores[0])else None,suffix_mass=scores[1]if np.isfinite(scores[1])else None,posterior_sha=H(z),frames=len(z)))
   if calls and calls%16==0:print('observer',calls,'scores',len(out),'seconds',round(time.monotonic()-st,1),flush=True)
 f=P/'phone-post.npz';np.savez_compressed(f,**cache);(P/'phone-receipt.json').write_text(json.dumps(dict(model_sha=sha(mpath),rows=out,actual_encoders=calls,actual_ctc_paths=paths_count,archive_sha=sha(f)),indent=2,allow_nan=False)+'\n');print('done',calls,len(out),paths_count,flush=True)
if __name__=='__main__':main()
