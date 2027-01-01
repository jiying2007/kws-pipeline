"""Actual same-budget dense audio encoder learning on broad synthetic speech:
scratch dense vs warm dense vs warm dense+local minimal-phone contrast. No query head."""
from pathlib import Path
import sys,json,hashlib,collections,time
import numpy as np,torch
from torch.nn import functional as F
P=Path(__file__).resolve().parent;R=P.parent;D=R/'v1350_query_coverage';sys.path.insert(0,str(R/'v1347_reciprocal'))
from cache import load_encoder,extract,sha,H
from local_model import Local,PHONES
from labels import targets,interval_mask
J=lambda p:json.loads(p.read_text())
def open_audio(d):
 fp={'v1350':D/'audio.npz','new_train':P/'new-train-audio.npz','check':P/'check-audio.npz'}
 return {k:np.load(v)for k,v in fp.items()if sha(v)==d['sources'][k]}
def main():
 torch.set_num_threads(2);torch.set_num_interop_threads(1);d=J(P/'manifest.json');A=open_audio(d)
 if set(A)!=set(d['sources']):raise ValueError('source archive')
 base,mu,sd,esh=load_encoder('baseline');D0=collections.defaultdict(dict);F0={};T0={};M0={};receipts=[];mass=np.zeros(40)
 for r in d['rows']:
  if r['split']!='TRAIN':continue
  if not r['qualified']:raise ValueError('train admission')
  y=A[r['pcm_source']][r['pcm_key']]
  if H(y)!=r['pcm_sha']:raise ValueError('PCM')
  x=(extract(y)-mu)/sd;Y,v=targets(r,len(x));cm=interval_mask(r,len(x),r['critical'])
  k=r['pair'],r['condition'],r['role'];D0[r['pair']][r['condition'],r['role']]=r;F0[k]=x;T0[k]=(Y,v);M0[k]=cm;mass+=Y.sum(0)
  receipts.append(dict(pair=r['pair'],condition=r['condition'],role=r['role'],pcm_sha=r['pcm_sha'],feature_sha=H(x),target_sha=H(Y),valid_frames=int(v.sum()),critical_frames=int(cm.sum())))
 if (mass<=0).any():raise ValueError(('missing class',np.flatnonzero(mass<=0).tolist()))
 w=np.clip(np.sqrt(np.median(mass[:39])/mass),.35,3.).astype(np.float32);w=torch.tensor(w)
 roots={root:[p for p,r in D0.items()if r['clean',0]['root']==root]for root in ('piper','kitten')};rng=np.random.default_rng(1352);orders={r:list(rng.permutation(v))for r,v in roots.items()};used=collections.Counter();S=[]
 for step in range(768):
  a=[]
  for i in range(8):
   r=('piper','kitten')[i%2];p=int(orders[r][used[r]%len(orders[r])]);used[r]+=1;c=('clean','white5')[int(rng.integers(2))];a.append([p,c])
  S.append(a)
 (P/'schedule.json').write_text(json.dumps(S,separators=(',',':'))+'\n');(P/'feature-receipt.json').write_text(json.dumps(dict(encoder_sha=esh,mean=mu.tolist(),std=sd.tolist(),class_mass=mass.tolist(),class_weights=w.tolist(),rows=receipts),separators=(',',':'))+'\n')
 for arm in ('scratch_dense','warm_dense','warm_pair'):
  torch.manual_seed(1352);m=Local(64)
  if arm!='scratch_dense':m.load_state_dict(base.state_dict())
  opt=torch.optim.AdamW(m.parameters(),lr=.001);start=time.monotonic();stats=collections.Counter();losses=[]
  for step,batch in enumerate(S):
   keys=[(p,c,i)for p,c in batch for i in (0,1)];N=max(len(F0[k])for k in keys);x=np.zeros((len(keys),N,40),np.float32);y=np.zeros_like(x);v=np.zeros((len(keys),N),bool)
   for j,k in enumerate(keys):
    n=len(F0[k]);x[j,:n]=F0[k];y[j,:n],v[j,:n]=T0[k]
   logp=F.log_softmax(m(torch.tensor(x)),dim=-1);Y=torch.tensor(y);V=torch.tensor(v);weighted=Y*w;ce=-(logp*weighted).sum(-1)[V].sum()/weighted.sum(-1)[V].sum()
   pl=[]
   for j,k in enumerate(keys):
    mask=M0[k]
    if not mask.any():continue
    r=D0[k[0]][k[1],k[2]];pos=r['critical'];exp=PHONES.index(r['qs'][r['role']][pos].rstrip('012'));foil=PHONES.index(r['qs'][1-r['role']][pos].rstrip('012'));a=logp[j,:len(mask)][torch.tensor(mask)]
    q=torch.logsumexp(a[:,[exp,foil]],dim=0)-np.log(len(a));pl.append(F.softplus(1-(q[0]-q[1])))
   pair=torch.stack(pl).mean()if pl else ce*0
   loss=ce+(.5*pair if arm=='warm_pair'else 0);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();stats['examples']+=len(keys);stats['valid_frames']+=int(v.sum());stats['critical_local_terms']+=len(pl);stats['pairs']+=len(batch);losses.append([float(ce.detach()),float(pair.detach())])
   if (step+1)%128==0:print(arm,step+1,np.mean(losses[-32:],0),round(time.monotonic()-start,1),flush=True)
  f=P/(arm+'-model.pt');torch.save(m.state_dict(),f);(P/(arm+'-fit.json')).write_text(json.dumps(dict(sha=sha(f),base_encoder_sha=esh,initialization='scratch'if arm=='scratch_dense'else 'warm',params=sum(v.numel()for v in m.parameters()),updates=len(S),counts=stats,manifest_sha=sha(P/'manifest.json'),schedule_sha=sha(P/'schedule.json'),feature_sha=sha(P/'feature-receipt.json'),seconds=time.monotonic()-start,last32=np.mean(losses[-32:],0).tolist()),indent=2)+'\n')
if __name__=='__main__':main()
