"""Equal matched content/update budget, single root vs cross-root.
Supervision masks unmatched native words; no CHECK fitting."""
import json,time,hashlib
from pathlib import Path
import numpy as np, torch
from torch.nn import functional as F
from local_model import Local
from piper_marks import targets
P=Path(__file__).resolve().parent
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def H(x):return hashlib.sha256(x.tobytes()).hexdigest()
def load():
 d=json.loads((P/'manifest.json').read_text());f=P/'features.npz';assert sha(f)==d['feature_sha'];z=np.load(f);X={}
 for r in d['rows']:
  a=z[r['key']];assert H(a)==r['feature_sha'];X[r['key']]=a
 return d,X
def cross_loss(h,y,roots):
 # Native-duration soft class mass gives a class centroid per root; OTHER excluded.
 # Contrast only phones supported with at least four frame-equivalents in each root.
 q=[];counts=[]
 for root in ('piper','kitten'):
  mask=torch.tensor([v==root for v in roots]);a=y[mask,:,:39].reshape(-1,39);b=h[mask].reshape(-1,h.shape[-1])
  count=a.sum(0);q.append(F.normalize(a.T@b/count[:,None].clamp_min(1),dim=-1));counts.append(count)
 keep=(counts[0]>=4)&(counts[1]>=4)
 if int(keep.sum())<2:return h.sum()*0
 logits=q[0][keep]@q[1][keep].T/.15;lab=torch.arange(len(logits));return .5*(F.cross_entropy(logits,lab)+F.cross_entropy(logits.T,lab))
def main():
 torch.set_num_threads(3);torch.set_num_interop_threads(1);d,X=load();tr=[r for r in d['rows']if r['split']=='TRAIN'];T={(r['pair'],r['root'],r['condition']):r for r in tr};rng=np.random.default_rng(1340);S=[[(int(p),('clean','white5','white10')[int(c)]) for p,c in zip(rng.integers(0,296,12),rng.integers(0,3,12))]for _ in range(384)];(P/'schedule.json').write_text(json.dumps(S)+'\n');out={}
 for arm in ('kitten','piper','mixed','mixed_cross'):
  allowed=[r for r in tr if arm.startswith('mixed')or r['root']==arm];Y={r['key']:targets(r['marks'],r['unknown'],r['frames'])for r in allowed};mass=sum(y.sum(0)for y in Y.values());weight=np.clip(np.sqrt(mass.sum()/40/np.maximum(mass,1)),.35,4);w=torch.tensor(weight,dtype=torch.float32);f=np.concatenate([X[r['key']]for r in allowed]);mean=f.mean(0);std=np.maximum(f.std(0),1e-4);torch.manual_seed(1340);m=Local();opt=torch.optim.AdamW(m.parameters(),lr=.001);losses=[];root_counts={'piper':0,'kitten':0};t0=time.monotonic()
  for step,sel in enumerate(S):
   rr=[T[p,('piper','kitten')[(i+step)%2]if arm.startswith('mixed')else arm,c]for i,(p,c)in enumerate(sel)];n=max(r['frames']for r in rr);x=np.zeros((12,n,40),np.float32);y=np.zeros_like(x)
   for j,r in enumerate(rr):
    a=X[r['key']];x[j,:len(a)]=(a-mean)/std;y[j,:len(a)]=Y[r['key']];root_counts[r['root']]+=1
   x=torch.from_numpy(x);y=torch.from_numpy(y);z,h=m(x,True);loss=-(y*w*F.log_softmax(z,-1)).sum()/(y*w).sum();loss=loss+(.15*cross_loss(h,y,[r['root']for r in rr]) if arm=='mixed_cross' else 0);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step();losses.append(float(loss.detach()))
   if (step+1)%96==0:print(arm,step+1,np.mean(losses[-32:]),round(time.monotonic()-t0,1),flush=True)
  fp=P/(arm+'-model.pt');torch.save(m.state_dict(),fp);out[arm]=dict(sha=sha(fp),params=sum(p.numel()for p in m.parameters()),updates=len(S),root_examples=root_counts,last32=float(np.mean(losses[-32:])),mean=mean.tolist(),std=std.tolist(),class_mass=mass.tolist(),seconds=time.monotonic()-t0)
  (P/'fit.json').write_text(json.dumps(dict(arms=out,manifest_sha=sha(P/'manifest.json'),schedule_sha=sha(P/'schedule.json')),indent=2)+'\n')
if __name__=='__main__':main()
