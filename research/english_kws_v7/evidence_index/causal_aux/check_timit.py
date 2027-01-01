"""Independent TIMIT exact phone sequence mass on both pair-shared spans."""
import json,sys,time,hashlib
from pathlib import Path
import numpy as np,torch
from scipy.special import logsumexp
from pairs import build
P=Path(__file__).resolve().parent;R=P.parent;PRE=R/'v1277_joint';sys.path.insert(0,str(PRE));from timit_contract import variants
sys.path.insert(0,str(R/'v1333_boundary_guard'));from phone_observer import ctc
J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda x:hashlib.sha256(x.tobytes()).hexdigest()
def main():
 from transformers import Wav2Vec2ForCTC
 D=J(P/'board.json');f=P/'audio.npz';assert sha(f)==D['archive_sha'];A=np.load(f);voc=J(PRE/'timit/vocab.json');assert voc['[PAD]']==53
 mpath=PRE/'timit/model.safetensors';assert sha(mpath)=='1a75f424f914ec186123d4825540a3a169bc83d3226cd84cf9deb424dffaaff8';torch.set_num_threads(3);torch.set_num_interop_threads(1);G,info=Wav2Vec2ForCTC.from_pretrained(str(PRE/'timit'),local_files_only=True,use_safetensors=True,output_loading_info=True,attn_implementation='eager');assert not any(info[k]for k in ('missing_keys','unexpected_keys','mismatched_keys'));G.eval().requires_grad_(False)
 out=[];cache={};n=0;count=0;st=time.monotonic()
 with torch.inference_mode():
  for key,rr,sp,cand in build([r for r in D['rows']if r['condition']=='clean']):
   for r in rr:
    x=A[r['key']];assert H(x)==r['pcm_sha'];u=x.astype(np.float32)/32768.;u=(u-u.mean())/np.sqrt(u.var()+1e-7);z=G(torch.tensor(u[None])).logits[0].log_softmax(-1).numpy();cache[r['key']]=z;n+=1;cent=200+320*np.arange(len(z));scores={}
    for kind in ('local','full'):
     a,b=sp[kind];q=z[(cent>=a)&(cent<b)];paths=[variants(c['phones'],voc)[0]for c in cand[kind]];val=[float(logsumexp([ctc(q,p)for p in pp]))for pp in paths];count+=sum(map(len,paths));scores[kind]=dict(logmass=[v if np.isfinite(v)else None for v in val],margin=val[0]-val[1]if all(np.isfinite(v)for v in val)else None,frames=len(q),paths=[len(p)for p in paths])
     if r['kind']=='juncture'and kind=='full':assert paths[0]==paths[1]and val[0]==val[1]
    out.append(dict(key=r['key'],group=r['group'],family=r['family'],kind=r['kind'],onset=r['onset'],condition=r['condition'],root=r['root'],carrier=r['carrier'],role=r['role'],pcm_sha=r['pcm_sha'],posterior_sha=H(z),spans=sp,scores=scores))
    if n%16==0:print(n,count,round(time.monotonic()-st,1),flush=True)
 f=P/'timit-post.npz';np.savez_compressed(f,**cache);(P/'timit-receipt.json').write_text(json.dumps(dict(actual_encoders=n,exact_paths=count,model_sha=sha(mpath),archive_sha=sha(f),rows=out),indent=2,allow_nan=False)+'\n');print('complete',n,count,flush=True)
if __name__=='__main__':main()
