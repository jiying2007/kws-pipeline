"""Broader cross-root synthetic training. Same schedule/features/causal model.
No teacher on CHECK, no target utterances, no CHECK fitting."""
import sys,json,time,hashlib,collections
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from local_model import Local
from piper_marks import targets
from distill import clock_indices,point,relation
P=Path(__file__).resolve().parent;R=P.parent;B=R/'v1344_interval_train'
J=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
H=lambda x:hashlib.sha256(x.tobytes()).hexdigest()
def main():
 arm=sys.argv[1]
 if arm not in ('baseline','point','relation'):raise ValueError('arm')
 torch.set_num_threads(2 if arm=='baseline'else 3);torch.set_num_interop_threads(1)
 D=J(P/'manifest.json');old=J(B/'manifest.json');a=P/'features.npz'
 if sha(a)!=D['feature_sha']:raise ValueError('features')
 rows=[r for r in D['rows']if r['split']=='TRAIN']
 if rows!=[r for r in old['rows']if r['split']=='TRAIN']:raise ValueError('frozen TRAIN')
 X=np.load(a);C={};Y={};mass=0
 for r in rows:
  k=r['key'];x=X[k]
  if H(x)!=r['feature_sha']:raise ValueError('feature')
  C[k]=x;y=targets(r['marks'],r['unknown'],r['frames']);mass=mass+y.sum(0);c=(np.arange(len(y))+1)*160-640;s,e=r['body_span'];y[(c>=s)&(c<e),39]=0;Y[k]=y
 f=np.concatenate(list(C.values()));mu=f.mean(0);sd=np.maximum(f.std(0),1e-4);w=torch.tensor(np.clip(np.sqrt(mass.sum()/40/np.maximum(mass,1)),.35,4),dtype=torch.float32);del f
 rng=np.random.default_rng(1345);schedule=[[(int(p),('clean','white5','white10')[int(c)])for p,c in zip(rng.integers(0,296,12),rng.integers(0,3,12))]for _ in range(768)]
 sp=P/'schedule.json';sb=json.dumps(schedule)+'\n'
 if sp.exists() and sp.read_text()!=sb:raise ValueError('schedule')
 if not sp.exists():sp.write_text(sb)
 T={(r['pair'],r['root'],r['condition']):r for r in rows};KD={}
 if arm!='baseline':
  t=J(P/'teacher.json');tf=P/'teacher-projected.npz'
  if sha(tf)!=t['archive_sha'] or t['manifest_sha']!=sha(B/'manifest.json'):raise ValueError('teacher archive')
  Z=np.load(tf)
  for r in t['rows']:
   q=Z[r['key']]
   if H(q)!=r['projected_sha'] or T[int(r['key'].split('|')[1]),r['key'].split('|')[2],'clean']['pcm_sha']!=r['pcm_sha']:raise ValueError('teacher receipt')
   KD[r['key']]=(q,r['samples'])
  if len(KD)!=240:raise ValueError('teacher count')
 torch.manual_seed(1345);model=Local(64);proj=nn.Linear(64,64,bias=False)
 opt=torch.optim.AdamW(list(model.parameters())+list(proj.parameters()),lr=.001);ls=[];ce_hist=[];aux_hist=[];stats=collections.Counter();st=time.monotonic()
 for step,sel in enumerate(schedule):
  rr=[T[p,('piper','kitten')[(i+step)%2],c]for i,(p,c)in enumerate(sel)];n=max(r['frames']for r in rr);xx=np.zeros((12,n,40),np.float32);yy=np.zeros_like(xx)
  ix=[];valid=[];target=[]
  for j,r in enumerate(rr):
   k=r['key'];x=C[k];xx[j,:len(x)]=(x-mu)/sd;yy[j,:len(x)]=Y[k]
   stats['examples_'+r['root']]+=1
   if arm!='baseline':
    kk=k.rsplit('|',1)[0]+'|clean'
    if kk in KD:
     t,samples=KD[kk];i,v=clock_indices(len(t),len(x),samples);stats['teacher_examples']+=1
    else:t=np.zeros((1,64),np.float32);i=np.zeros(1,np.int64);v=np.zeros(1,bool)
    ix.append(np.clip(i,0,n-1));valid.append(v);target.append(t)
  x=torch.from_numpy(xx);y=torch.from_numpy(yy);z,h=model(x,True);ce=-(y*w*F.log_softmax(z,-1)).sum()/(y*w).sum();loss=ce;aux=z.sum()*0
  if arm!='baseline':
   N=max(map(len,ix));I=np.zeros((12,N),np.int64);V=np.zeros((12,N),bool);U=np.zeros((12,N,64),np.float32)
   for j,(i,v,t)in enumerate(zip(ix,valid,target)):I[j,:len(i)]=i;V[j,:len(v)]=v;U[j,:len(t)]=t
   s=proj(h.gather(1,torch.from_numpy(I)[:,:,None].expand(-1,-1,64)));v=torch.from_numpy(V);t=torch.from_numpy(U)
   aux=point(s,t,v)if arm=='point'else relation(s,t,v);loss=ce+.7*aux;stats['valid_teacher_frames']+=int(v.sum())
   if arm=='relation':
    for lag in (1,2,4,8):stats['valid_teacher_pairs']+=int((v[:,lag:]&v[:,:-lag]).sum())
  opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
  ls.append(float(loss.detach()));ce_hist.append(float(ce.detach()));aux_hist.append(float(aux.detach()))
  if (step+1)%192==0:print(arm,step+1,np.mean(ls[-32:]),np.mean(ce_hist[-32:]),np.mean(aux_hist[-32:]),round(time.monotonic()-st,1),flush=True)
 fp=P/(arm+'-model.pt');torch.save(model.state_dict(),fp)
 pp=P/(arm+'-projector.pt');torch.save(proj.state_dict(),pp)
 rec=dict(sha=sha(fp),projector_sha=sha(pp),params=sum(v.numel()for v in model.parameters()),train_only_params=sum(v.numel()for v in proj.parameters()),width=64,updates=len(schedule),examples=len(schedule)*12,stats=stats,last32=float(np.mean(ls[-32:])),ce_last32=float(np.mean(ce_hist[-32:])),aux_last32=float(np.mean(aux_hist[-32:])),mean=mu.tolist(),std=sd.tolist(),seconds=time.monotonic()-st,manifest_sha=sha(P/'manifest.json'),schedule_sha=sha(sp))
 (P/(arm+'-fit.json')).write_text(json.dumps(rec,indent=2)+'\n')
if __name__=='__main__':main()
