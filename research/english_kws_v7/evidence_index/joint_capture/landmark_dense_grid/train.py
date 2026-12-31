"""Matched small four-class heads; fit only on FIT and lock gate on CAL."""
import json,hashlib,time
from pathlib import Path
import numpy as np,torch
from torch import nn
from cues import labels,features
P=Path(__file__).resolve().parent;J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
torch.set_num_threads(2)
D=J(P/'board.json');Z=np.load(P/'features.npz');assert sha(P/'features.npz')==D['features_sha']
rows=D['rows'];features_cache={}
for r in rows:
 k=r['key'];F=Z[k];t=Z[k+'|release'];cr=Z[k+'|clean_rms'];assert H(F)==r['features_sha'] and H(t)==r['release_sha'];features_cache[k]=(t,F,cr)
from events import event_score,measure,select
# Fixed background-only streams; never used for training/CAL. Separate exploratory report, not FAR acceptance.
background=[]
for i in range(24):
 rng=np.random.default_rng(131811+i);u=rng.normal(size=48000);u=(u+np.roll(u,1)+np.roll(u,2))/3;u=u/np.sqrt((u*u).mean())*.02
 t,f=features(u);background.append((t,f))
results={};allpost={};clock=time.monotonic()
for arm in ('fixed','wave'):
 X=[];Y=[];W=[]
 for r in rows:
  if r['part']!='fit':continue
  t,x,cr=features_cache[r['key']];y,w=labels(t,r['span'],r['cue'],r['role'],cr,arm);X.append(x);Y.append(y);W.append(w)
 X=np.concatenate(X);Y=np.concatenate(Y);W=np.concatenate(W);assert set(Y[W>0])==set(range(4))
 mu=X[W>0].mean(0);sd=X[W>0].std(0).clip(.1,None);XT=torch.tensor((X-mu)/sd);YT=torch.tensor(Y);WT=torch.tensor(W,dtype=torch.float32)
 torch.manual_seed(1318);m=nn.Sequential(nn.Linear(X.shape[1],24),nn.Tanh(),nn.Linear(24,4));opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.01)
 groups=[np.flatnonzero((Y==i)&(W>0))for i in range(4)];rng=np.random.default_rng(1318)
 losses=[]
 for step in range(384):
  i=np.concatenate([rng.choice(g,32,replace=True)for g in groups]);p=m(XT[i]);loss=(nn.functional.cross_entropy(p,YT[i],reduction='none')*WT[i]).mean();opt.zero_grad();loss.backward();opt.step();losses.append(float(loss.detach()))
 post={}
 with torch.inference_mode():
  for r in rows:
   t,x,_=features_cache[r['key']];p=m(torch.tensor((x-mu)/sd)).softmax(-1).numpy();post[r['key']]=(p,t)
  bpost=[(m(torch.tensor((x-mu)/sd)).softmax(-1).numpy(),t)for t,x in background]
 model={k:v.detach().numpy()for k,v in m.state_dict().items()};np.savez_compressed(P/(arm+'-model.npz'),**model,mu=mu,sd=sd)
 (th,cm),cand=select(rows,post)
 result=dict(params=sum(p.numel()for p in m.parameters()),updates=384,fit_windows=len(X),fit_classes=[int(len(g))for g in groups],last_loss=float(np.mean(losses[-32:])),threshold=th,cal=cm,threshold_curve=cand,results={},background={})
 for condition in ('clean','10dB','5dB'):
  for root in (None,'kitten','piper'):
   for pos in (None,'initial','medial'):
    k='|'.join(str(i)for i in (condition,root,pos));result['results'][k]={'fixed_05':measure(rows,post,.5,'check',condition,root,pos),'cal_locked':measure(rows,post,th,'check',condition,root,pos)}
 for name,h in [('fixed_05',.5),('cal_locked',th)]:
  result['background'][name]=sum(event_score(p,t,h,dict(role=-1,span=[0,0]))['false']for p,t in bpost)
 result['background_seconds']=72
 # Raw probabilities and releases retained for replay.
 np.savez_compressed(P/(arm+'-post.npz'),**{k:p for k,(p,t)in post.items()})
 results[arm]=result
 print(arm,'fit windows',len(X),'th',th,'cal',cm['hit'],cm['false'],'check',[(c,result['results'][c+'|None|None']['cal_locked']['hit'],result['results'][c+'|None|None']['cal_locked']['false'])for c in ('clean','10dB','5dB')],flush=True)
(P/'train-result.json').write_text(json.dumps(dict(results=results,elapsed=time.monotonic()-clock,scope='Synthetic proxy-event match only; corrected generator mark ±100ms, no independent human truth or product gate. No extra whole-word rejection.'),indent=2)+'\n')
