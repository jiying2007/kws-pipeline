"""Matched hard/soft alignment candidates. Only TRAIN used to fit normalization, class weighting, schedule."""
import json,hashlib,time
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from local_model import Local
from local_data import targets,H,sha
P=Path(__file__).resolve().parent

def load():
 d=json.loads((P/'local-manifest.json').read_text());fp=P/'local-features.npz';assert sha(fp)==d['feature_archive_sha'];z=np.load(fp);mu=np.array(d['mean'],np.float32);sd=np.maximum(np.array(d['std'],np.float32),1e-4);X={}
 for r in d['rows']:
  a=z[r['key']];assert H(a)==r['feature_sha'];X[r['key']]=(a-mu)/sd
 return d,X

def main():
 torch.set_num_threads(3);torch.set_num_interop_threads(1);d,X=load();tr=[r for r in d['rows']if r['split']=='TRAIN'];rng=np.random.default_rng(1339);schedule=rng.integers(0,len(tr),(256,12)).tolist();(P/'local-schedule.json').write_text(json.dumps(schedule)+'\n');report={}
 for arm,width in [('hard',0),('soft',640)]:
  Y={r['key']:targets(r['marks'],r['frames'],width)for r in tr};mass=sum(y.sum(0)for y in Y.values());weight=np.clip(np.sqrt(mass.sum()/40/np.maximum(mass,1)),.35,4);weight=torch.tensor(weight,dtype=torch.float32);torch.manual_seed(1339);m=Local();opt=torch.optim.AdamW(m.parameters(),lr=.001);t0=time.monotonic();losses=[]
  for step,sel in enumerate(schedule):
   rr=[tr[i]for i in sel];n=max(r['frames']for r in rr);x=np.zeros((len(rr),n,40),np.float32);y=np.zeros_like(x)
   for j,r in enumerate(rr):a=X[r['key']];x[j,:len(a)]=a;y[j,:len(a)]=Y[r['key']]
   x=torch.from_numpy(x);y=torch.from_numpy(y);z=m(x);loss=-(y*weight*F.log_softmax(z,-1)).sum()/(y*weight).sum();opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step();losses.append(float(loss.detach()))
   if (step+1)%64==0:print(arm,step+1,np.mean(losses[-32:]),round(time.monotonic()-t0,1),flush=True)
  fp=P/(arm+'-local.pt');torch.save(m.state_dict(),fp);report[arm]=dict(model_sha=sha(fp),params=sum(p.numel()for p in m.parameters()),updates=len(schedule),examples=len(schedule)*len(schedule[0]),last32=np.mean(losses[-32:]),training_class_mass=mass.tolist(),weight=weight.tolist(),seconds=time.monotonic()-t0)
  (P/'local-fit.json').write_text(json.dumps(dict(arms=report,manifest_sha=sha(P/'local-manifest.json'),schedule_sha=sha(P/'local-schedule.json')),indent=2)+'\n')
if __name__=='__main__':main()
