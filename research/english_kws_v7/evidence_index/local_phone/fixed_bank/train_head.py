"""Equal-capacity dedicated heads, same TRAIN crops/labels/schedule; no CHECK fit."""
import sys,json,time,collections,hashlib,numpy as np,torch
from pathlib import Path
from torch import nn
import torch.nn.functional as F
P=Path(__file__).resolve().parent
from fixed_prepare import J,sha,H
class Head(nn.Module):
 def __init__(self):
  super().__init__();self.net=nn.Sequential(nn.Linear(8*64,64),nn.ReLU(),nn.Linear(64,2))
 def forward(self,x):return self.net(x.flatten(1))
def main():
 torch.set_num_threads(2);torch.set_num_interop_threads(1)
 d=J(P/'feature-receipt.json');o=J(P/'observer-receipt.json');obs={r['key']:r for r in o['rows']};rows=d['rows'];a=[r for r in rows if r['split']=='TRAIN'and r['mode']in ('oracle','negative_end') and r['whole_support']and (obs[r['origin']]['admitted'] or (r['mode']=='negative_end' and obs[r['origin']]['body_exact'] and obs[r['origin']]['observed_targets']==[0,0]))];train={r['key']:r for r in a};groups=collections.defaultdict(list);report=collections.Counter()
 for r in a:
  rt=r['root'];g=str(r['label'])if r['label']>=0 else r['stratum'];groups[rt,g].append(r['key']);report[rt+'|'+g]+=1
 classes=('0','1','same_prefix','cross_mix','easy','carrier_only');roots=('piper','kitten','flite')
 for rt in roots:
  for g in classes:assert groups[rt,g],(rt,g)
 rng=np.random.default_rng(1377);S=[[str(rng.choice(groups[rt,g]))for rt in roots for g in classes]for _ in range(256)]
 (P/'schedule.json').write_text(json.dumps(S,separators=(',',':'))+'\n');(P/'train-admission.json').write_text(json.dumps(dict(groups=report,actual_unique=len({k for a in S for k in a}),training_rows=len(a)),indent=2)+'\n')
 print('TRAIN',len(a),report,flush=True)
 for arm in ('compact','tdt'):
  f=P/(arm+'.npz');assert sha(f)==d[arm+'_archive_sha'];z=np.load(f);h=np.stack([z[r['key']]for r in a]);assert all(H(z[r['key']])==r[arm+'_sha']for r in rows);t0=time.monotonic()
  if arm=='tdt':
   # Unsupervised TRAIN-only PCA to 64 channels across the 8 pooled spans.
   flat=torch.tensor(h.reshape(-1,1024));mean=flat.mean(0);torch.manual_seed(1377);_,_,basis=torch.pca_lowrank(flat-mean,q=64,center=False,niter=3);mean=mean.numpy();basis=basis.numpy();x=np.stack([(z[r['key']]-mean)@basis for r in rows])
  else:
   mean=np.zeros(64,np.float32);basis=np.eye(64,dtype=np.float32);x=np.stack([z[r['key']]for r in rows])
  lookup={r['key']:i for i,r in enumerate(rows)};q=x[[lookup[r['key']]for r in a]];mu=q.mean((0,1));sd=q.std((0,1)).clip(1e-4);x=((x-mu)/sd).astype(np.float32)
  np.savez(P/(arm+'-transform.npz'),mean=mean,basis=basis,mu=mu,sd=sd)
  torch.manual_seed(1377);net=Head();optim=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01);history=[]
  for b in S:
   y=np.zeros((len(b),2),np.float32)
   for i,k in enumerate(b):
    label=train[k]['label']
    if label>=0:y[i,label]=1
   y=torch.tensor(y);p=net(torch.tensor(x[[lookup[k]for k in b]]));loss=F.binary_cross_entropy_with_logits(p,y,reduction='none');v=(loss[y>0].mean()+loss[y==0].mean())/2
   optim.zero_grad();v.backward();optim.step();history.append(float(v.detach()))
  f=P/(arm+'-head.pt');torch.save(net.state_dict(),f)
  with torch.no_grad():scores=net(torch.tensor(x)).numpy()
  np.save(P/(arm+'-scores.npy'),scores);meta=dict(head_sha=sha(f),transform_sha=sha(P/(arm+'-transform.npz')),score_sha=sha(P/(arm+'-scores.npy')),parameters=sum(p.numel()for p in net.parameters()),updates=len(S),presentations=sum(map(len,S)),same_schedule_sha=sha(P/'schedule.json'),loss_last32=float(np.mean(history[-32:])),seconds=time.monotonic()-t0)
  (P/(arm+'-fit.json')).write_text(json.dumps(meta,indent=2)+'\n');print(arm,meta,flush=True)
if __name__=='__main__':main()
