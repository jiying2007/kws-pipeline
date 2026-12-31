"""Physically uniform release grid, independent of labels, one balanced voice/context per family/root."""
import json,hashlib,sys,time
from pathlib import Path
import numpy as np,torch
from safetensors.torch import load_file
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'restore/older/v160/upstream'));from p4mbfa.model import MbfaCNN
J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
A=R/'v1316_foundation/assets/mbfa';prior=J(A.parent.parent/'mbfa-local.json');assert sha(A/'model.safetensors')==prior['model_sha'];cfg=J(A/'config.json');m=MbfaCNN();m.load_config_state_dict(cfg['model_config']);m.make_model();m.load_state_dict(load_file(str(A/'model.safetensors')),strict=True);m.eval().requires_grad_(False);torch.set_num_threads(3)
D=J(P/'board.json');Z=np.load(P/'full.npz');assert sha(P/'full.npz')==D['full_sha'];tokens=cfg['labels']['tokens']
out={};rows=[];clock=time.monotonic()
selected=[r for r in D['rows']if r['carrier']==0 and r['source'].split('-')[-1] in ('edith','eleanor','602','604')]
assert len(selected)==144
with torch.inference_mode():
 for r in selected:
  x=Z[r['key']];assert H(x)==r['pcm_sha'];v=x.astype(np.float64)/32768.;t=np.arange(1920,len(v)+1,1280);cs=np.cumsum(v*v);rms=np.sqrt(cs[t-1]/t).clip(1e-4,None)
  w=np.stack([v[e-1920:e]/a for e,a in zip(t,rms)]).astype(np.float32)
  E=m.encode(torch.from_numpy(w));l=m.classify(E)[0][:,12].numpy()
  k=r['key'];out[k]=l;out[k+'|release']=t;rows.append(dict(key=k,frames=len(t),posterior_sha=H(l),release_sha=H(t),pcm_sha=r['pcm_sha']))
  if len(rows)%12==0:print(len(rows),sum(q['frames']for q in rows),round(time.monotonic()-clock,1),flush=True)
np.savez_compressed(P/'mbfa-grid.npz',**out);(P/'mbfa-grid-receipt.json').write_text(json.dumps(dict(rows=rows,model_sha=prior['model_sha'],actual_examples=sum(r['frames']for r in rows),archive_sha=sha(P/'mbfa-grid.npz'),tokens=tokens,elapsed=time.monotonic()-clock),indent=2)+'\n')
