"""Actual equal-budget causal ownership-only versus multi-task training."""
import json,hashlib,collections,time
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from model import CausalAux
P=Path(__file__).resolve().parent;J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
def main():
 torch.set_num_threads(3);torch.set_num_interop_threads(1);D=J(P/'manifest.json');assert sha(P/'features.npz')==D['archive_sha'];Z=np.load(P/'features.npz');mu=np.array(D['train_mean'],np.float32);sd=np.array(D['train_scale'],np.float32);X={};train=[r for r in D['rows']if r['split']=='TRAIN']
 energy=np.concatenate([Z[r['key']].mean(1)for r in train]);emu=np.float32(energy.mean());esd=np.float32(max(energy.std(),1e-4))
 for r in train:
  x=Z[r['key']];assert H(x)==r['feature_sha'];e=(x.mean(1)-emu)/esd;X[r['key']]=np.repeat(e[:,None],40,axis=1).astype(np.float32)
 g=collections.defaultdict(dict)
 for r in train:g[r['group'],r['onset']][r['role'],r['condition']]=r
 assert len(g)==48 and all(len(v)==6 for v in g.values());nominal=sorted(g);qualified=[k for k in nominal if g[k][0,'clean']['qualified']];assert len(qualified)==29
 specs=[('energy_only',nominal,True)]
 out={};schedules={}
 for name,cells,aux in specs:
  rng=np.random.default_rng(1336);schedule=[]
  for step in range(512):
   sel=[]
   for _ in range(4):
    pair=cells[int(rng.integers(len(cells)))];sel.append(dict(pair=list(pair),budget=int(rng.integers(2)),noise=('white5','white10')[int(rng.integers(2))],bg_role=int(rng.integers(2)),bg_cond=('clean','white5','white10')[int(rng.integers(3))]))
   schedule.append(sel)
  schedules[name]=schedule;torch.manual_seed(1336);m=CausalAux();opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01);losses=[];cov=collections.Counter();t0=time.monotonic()
  for step,sel in enumerate(schedule):
   examples=[]
   for z in sel:
    pair=tuple(z['pair']);v=g[pair];j=z['budget'];cov[(str(v[0,'clean']['family'])+'|'+str(v[0,'clean']['onset']))]+=1
    for role in (0,1):
     for cond in ('clean',z['noise']):
      r=v[role,cond];examples.append((r,r['release'][j],r['ownership'],r['presence'],1.))
    r=v[z['bg_role'],z['bg_cond']];examples.append((r,r['background'],0,0,0.))
   assert len(examples)==20
   times=[e[1]for e in examples];b=np.zeros((len(examples),max(times),40),np.float32);q=[]
   for i,(r,t,y,z,w)in enumerate(examples):
    x=X[r['key']];assert 0<t<=len(x);b[i,:t]=x[:t];q.append(r['query'])
   yy=torch.tensor([[e[2],e[3]]for e in examples],dtype=torch.float32);mask=torch.tensor([e[4]for e in examples]);logit=m(torch.from_numpy(b),torch.tensor(q,dtype=torch.float32))[torch.arange(len(examples)),torch.tensor(times)-1]
   own=F.binary_cross_entropy_with_logits(logit[:,0],yy[:,0]);pres=(F.binary_cross_entropy_with_logits(logit[:,1],yy[:,1],reduction='none')*mask).sum()/mask.sum();loss=own+(.5*pres if aux else 0)
   if not torch.isfinite(loss):raise ValueError('nonfinite')
   opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step();losses.append([float(own.detach()),float(pres.detach())])
   if (step+1)%128==0:print(name,step+1,np.mean(losses[-32:],0).tolist(),round(time.monotonic()-t0,1),flush=True)
  f=P/(name+'-model.pt');m.eval();torch.save(dict(state=m.state_dict(),mu=mu,sd=sd,energy_mu=float(emu),energy_sd=float(esd),arm=name),f);out[name]=dict(params=sum(p.numel()for p in m.parameters()),updates=len(losses),instances=len(losses)*20,train_pairs=len(cells),coverage=dict(cov),last32=np.mean(losses[-32:],0).tolist(),model_sha=sha(f),fit_seconds=time.monotonic()-t0)
 assert len(schedules['energy_only'])==512
 (P/'control-schedule.json').write_text(json.dumps(schedules,separators=(',',':'))+'\n');(P/'control-fit-receipt.json').write_text(json.dumps(dict(arms=out,manifest_sha=sha(P/'manifest.json'),schedule_sha=sha(P/'control-schedule.json'),protocol_sha=sha(P/'protocol.json')),indent=2)+'\n')
if __name__=='__main__':main()
