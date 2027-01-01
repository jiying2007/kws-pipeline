"""Frozen nominal-window auxiliary and true dense causal first-callback evaluation."""
import json,collections,time,hashlib
from pathlib import Path
import numpy as np,torch
from model import CausalAux
P=Path(__file__).resolve().parent;J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda v:hashlib.sha256(v.tobytes()).hexdigest()
def first_event(logit):
 run=0
 for i,p in enumerate(logit):
  run=run+1 if p>=0 else 0
  if run>=3:return (i+1)*160
 return None
def main():
 torch.set_num_threads(2);torch.set_num_interop_threads(1);D=J(P/'manifest.json');F=J(P/'combined-fit-receipt.json');assert F['manifest_sha']==sha(P/'manifest.json')and F['protocol_sha']==sha(P/'protocol.json')and sha(P/'features.npz')==D['archive_sha'];z=np.load(P/'features.npz');mu=np.array(D['train_mean'],np.float32);sd=np.array(D['train_scale'],np.float32);out={}
 for arm,a in F['arms'].items():
  f=P/(arm+'-model.pt');assert sha(f)==a['model_sha'];c=torch.load(f,weights_only=False);m=CausalAux();m.load_state_dict(c['state']);m.eval();rows=[];post={};t0=time.monotonic()
  with torch.inference_mode():
   for r in D['rows']:
    x=z[r['key']];assert H(x)==r['feature_sha'];x=np.repeat(((x.mean(1)-c['energy_mu'])/c['energy_sd'])[:,None],40,axis=1).astype(np.float32)if arm=='energy_only'else(x-mu)/sd;q=torch.tensor([r['query']],dtype=torch.float32);p=m(torch.from_numpy(x[None]),q)[0].numpy();assert len(p)==len(x);post[r['key']]=p
    rr=dict(r,early=p[r['release'][0]-1].tolist(),late=p[r['release'][1]-1].tolist(),first_event=first_event(p[:,0]),post_sha=H(p))
    t=rr['first_event'];a,b=r['body_interval'];rr['event']='reject'if t is None and r['role']==0 else'miss'if t is None else'false'if r['role']==0 else'hit'if a<=t<=b+8000 else'wrong_time'
    rows.append(rr)
  f=P/(arm+'-post.npz');np.savez_compressed(f,**post);out[arm]=dict(rows=rows,post_sha=sha(f),actual=len(rows),host_elapsed=time.monotonic()-t0);print(arm,len(rows),out[arm]['host_elapsed'],flush=True)
 (P/'eval-receipt.json').write_text(json.dumps(dict(arms=out,fit_receipt_sha=sha(P/'combined-fit-receipt.json')),indent=2)+'\n')
if __name__=='__main__':main()
