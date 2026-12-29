"""Real native equivalent low-rank weight folding; no original checkpoint mutation."""
import json,hashlib,time
from pathlib import Path
import numpy as np,torch
from torch import nn
from native_large import load_large
from internal_adapter import InternalAdapters,folded_weight
P=Path(__file__).resolve().parent;R=P.parent/'restore/KWS-V1271-Large-Direct-Gradient'
J=lambda p:json.load(open(p));sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
torch.set_num_threads(3);torch.set_num_interop_threads(1)
G=load_large(P/'large.pth');A=InternalAdapters(G,J(P/'freeze.json')['names']);mods=dict(G.named_modules());Z=np.load(R/'reference-features.npz');keys=Z.files[::3][:8];out={}
A.active=False
t=time.monotonic()
with torch.no_grad():
 for k in keys:
  x=torch.tensor(Z[k][None]);G(x,torch.tensor([len(Z[k])]))
out['base']=dict(forwards=len(keys),seconds=time.monotonic()-t,audio_seconds=sum(len(Z[k])*.01 for k in keys))
for arm in ('unanchored','anchored','paired'):
 f=P/(arm+'.npz');assert sha(f)==J(P/(arm+'.json'))['sha'];A.load_state_dict({k:torch.tensor(v)for k,v in np.load(f).items()})
 A.active=True;ref=[];fold=[];t=time.monotonic()
 with torch.no_grad():
  for k in keys:
   x=torch.tensor(Z[k][None]);ref.append(G(x,torch.tensor([len(Z[k])]))[0].numpy())
 t1=time.monotonic();original=[]
 for name,ad in zip(A.names,A.adapters):
  m=mods[name];original.append(m.weight);m.weight=nn.Parameter(folded_weight(m,ad),requires_grad=False)
 A.active=False
 with torch.no_grad():
  for k in keys:
   x=torch.tensor(Z[k][None]);fold.append(G(x,torch.tensor([len(Z[k])]))[0].numpy())
 t2=time.monotonic()
 for name,w in zip(A.names,original):mods[name].weight=w
 residual=max(float(np.max(abs(a-b)))for a,b in zip(ref,fold));n=sum(int(np.count_nonzero(a.argmax(-1)!=b.argmax(-1)))for a,b in zip(ref,fold))
 out[arm]=dict(forwards=2*len(keys),max_logp_delta=residual,argmax_disagree=n,hook_seconds=t1-t,fold_seconds=t2-t1,passes=residual<.001 and n==0)
 print(arm,out[arm],flush=True)
A.close();assert sha(P/'large.pth')=='13c3e0bb320bfe46f33910a60e241d6292fc2aa49ba78584fc8025f1f052eca5'
(P/'fold-result.json').write_text(json.dumps(out,indent=2)+'\n')
