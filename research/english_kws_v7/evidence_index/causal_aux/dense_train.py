"""Exposed repair candidate: actual dense causal background supervision."""
import json,hashlib,collections,time
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from model import CausalAux
P=Path(__file__).resolve().parent;J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
def main():
 torch.set_num_threads(3);torch.set_num_interop_threads(1);D=J(P/'manifest.json');assert sha(P/'features.npz')==D['archive_sha'];Z=np.load(P/'features.npz');mu=np.array(D['train_mean'],np.float32);sd=np.array(D['train_scale'],np.float32);X={};train=[r for r in D['rows']if r['split']=='TRAIN'];g=collections.defaultdict(dict)
 for r in train:
  x=Z[r['key']];assert H(x)==r['feature_sha'];X[r['key']]=(x-mu)/sd;g[r['group'],r['onset']][r['role'],r['condition']]=r
 S=J(P/'schedule.json')['dual_qualified'];assert len(S)==512;torch.manual_seed(1336);m=CausalAux();opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01);losses=[];t0=time.monotonic();poscount=negcount=0
 for step,sel in enumerate(S):
  examples=[]
  for z in sel:
   v=g[tuple(z['pair'])];j=z['budget']
   for role in (0,1):
    for cond in ('clean',z['noise']):
     r=v[role,cond];assert r['qualified'];examples.append((r,len(X[r['key']]),r['release'][j],1.))
   r=v[z['bg_role'],z['bg_cond']];examples.append((r,r['background'],r['background'],0.))
  assert len(examples)==20
  times=[e[1]for e in examples];b=np.zeros((20,max(times),40),np.float32);q=[];pp=np.zeros((20,max(times)),bool);nn=np.zeros_like(pp)
  for i,(r,t,release,full)in enumerate(examples):
   x=X[r['key']];b[i,:t]=x[:t];q.append(r['query']);clk=(np.arange(t)+1)*160
   if not full or r['role']==0:nn[i,:t]=True
   else:
    a,e=r['body_interval'];pp[i,:t]=(clk>=e)&(clk<=e+3840);nn[i,:t]=(clk<a-640)|(clk>e+8000)
  assert not np.any(pp&nn);assert pp.any()and nn.any();poscount+=int(pp.sum());negcount+=int(nn.sum())
  logits=m(torch.from_numpy(b),torch.tensor(q,dtype=torch.float32));p=logits[:,:,0];own=.5*F.softplus(-p[torch.from_numpy(pp)]).mean()+.5*F.softplus(p[torch.from_numpy(nn)]).mean()
  pres=logits[torch.arange(20),torch.tensor([e[2]for e in examples])-1,1];py=torch.tensor([e[0]['presence']for e in examples],dtype=torch.float32);mask=torch.tensor([e[3]for e in examples]);aux=(F.binary_cross_entropy_with_logits(pres,py,reduction='none')*mask).sum()/mask.sum();loss=own+.5*aux
  if not torch.isfinite(loss):raise ValueError('nonfinite')
  opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step();losses.append([float(own.detach()),float(aux.detach())])
  if (step+1)%128==0:print(step+1,np.mean(losses[-32:],0).tolist(),round(time.monotonic()-t0,1),flush=True)
 f=P/'dense_bg_qualified-model.pt';m.eval();torch.save(dict(state=m.state_dict(),mu=mu,sd=sd,arm='dense_bg_qualified'),f);(P/'dense-fit-receipt.json').write_text(json.dumps(dict(params=sum(p.numel()for p in m.parameters()),updates=512,instances=512*20,positive_frame_supervision=poscount,negative_frame_supervision=negcount,model_sha=sha(f),schedule_sha=sha(P/'schedule.json'),dense_protocol_sha=sha(P/'dense_protocol.json'),last32=np.mean(losses[-32:],0).tolist(),fit_seconds=time.monotonic()-t0),indent=2)+'\n');print('done',poscount,negcount,flush=True)
if __name__=='__main__':main()
