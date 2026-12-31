"""Matched grid: frozen all-class competition vs DEV-only bias and feature readout."""
import json,hashlib,time
from pathlib import Path
import numpy as np,torch
from torch import nn
from cues import labels
from events import measure,select
P=Path(__file__).resolve().parent;J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
torch.set_num_threads(2);D=J(P/'board.json');Z=np.load(P/'features.npz');R=J(P/'mbfa-grid-receipt.json');Q=np.load(P/'mbfa-grid.npz');assert sha(P/'mbfa-grid.npz')==R['archive_sha']
tok=R['tokens'];V,B,S=map(tok.index,['v','b','SIL']);other=[i for i in range(len(tok))if i not in {V,B,S}]
lookup={r['key']:r for r in D['rows']};rows=[];xdata={};base={}
for rec in R['rows']:
 k=rec['key'];r=lookup[k];rows.append(r);l=Q[k];t=Q[k+'|release'];assert H(l)==rec['posterior_sha']and H(t)==rec['release_sha']and rec['pcm_sha']==r['pcm_sha']
 T=Z[k+'|release'];F=Z[k];cr=Z[k+'|clean_rms'];i=np.searchsorted(T,t);assert np.array_equal(T[i],t)
 C=np.stack([l[:,V],l[:,B],l[:,other].max(1),l[:,S]],1);base[k]=(torch.tensor(C).softmax(-1).numpy(),t)
 y,w=labels(t,r['span'],r['cue'],r['role'],cr[i],'fixed')
 xdata[k]=(C,F[i],y,w,t)
def report(post):
 (th,cal),curve=select(rows,post)
 res=dict(threshold=th,cal=cal,threshold_curve=curve,results={})
 for c in ('clean','10dB','5dB'):
  for root in (None,'kitten','piper'):
   for p in (None,'initial','medial'):
    key='|'.join(str(i)for i in (c,root,p));res['results'][key]=dict(fixed_05=measure(rows,post,.5,'check',c,root,p),cal_locked=measure(rows,post,th,'check',c,root,p))
 print('th',th,'cal',cal['hit'],cal['false'],'check',[(c,res['results'][c+'|None|None']['cal_locked']['hit'],res['results'][c+'|None|None']['cal_locked']['false'])for c in ('clean','10dB','5dB')],flush=True)
 return res
results={'frozen':report(base)}
# Pure additive bias exactly preserves the role delta under same scores.
class Bias(nn.Module):
 def __init__(self):super().__init__();self.bias=nn.Parameter(torch.zeros(4))
 def forward(self,x):return x+self.bias
for mode in ('bias','affine','fusion'):
 data=[xdata[r['key']]for r in rows if r['part']=='fit']
 X=np.concatenate([np.concatenate([a,b],1)if mode=='fusion' else a for a,b,y,w,t in data]);Y=np.concatenate([y for a,b,y,w,t in data]);W=np.concatenate([w for a,b,y,w,t in data]);groups=[np.flatnonzero((Y==i)&(W>0))for i in range(4)];assert all(len(g)>0 for g in groups)
 mu=X[W>0].mean(0)if mode!='bias' else np.zeros(X.shape[1],np.float32);sd=X[W>0].std(0).clip(.1,None) if mode!='bias' else np.ones(X.shape[1],np.float32);XT=torch.tensor((X-mu)/sd);YT=torch.tensor(Y);WT=torch.tensor(W,dtype=torch.float32)
 torch.manual_seed(1318);m=Bias()if mode=='bias' else nn.Linear(X.shape[1],4);opt=torch.optim.AdamW(m.parameters(),lr=.01,weight_decay=.01);rng=np.random.default_rng(1318)
 for step in range(384):
  i=np.concatenate([rng.choice(g,32,replace=True)for g in groups]);l=(nn.functional.cross_entropy(m(XT[i]),YT[i],reduction='none')*WT[i]).mean();opt.zero_grad();l.backward();opt.step()
 post={}
 with torch.inference_mode():
  for r in rows:
   a,b,y,w,t=xdata[r['key']];x=np.concatenate([a,b],1)if mode=='fusion'else a;post[r['key']]=(m(torch.tensor((x-mu)/sd)).softmax(-1).numpy(),t)
 print(mode,flush=True);result=report(post);result.update(params=sum(p.numel()for p in m.parameters()),updates=384,fit_windows=len(X),fit_classes=[len(g)for g in groups])
 np.savez_compressed(P/(mode+'-model.npz'),**{k:v.detach().numpy()for k,v in m.state_dict().items()},mu=mu,sd=sd);np.savez_compressed(P/(mode+'-grid-post.npz'),**{k:p for k,(p,t)in post.items()});results[mode]=result
# matched-grid replay of prior dense acoustic head (trained on larger fit board, descriptive only)
for mode in ('fixed','wave'):
 A=np.load(P/(mode+'-post.npz'));post={}
 for r in rows:
  k=r['key'];t=xdata[k][-1];T=Z[k+'|release'];post[k]=(A[k][np.searchsorted(T,t)],t)
 print(mode+'-matched (larger FIT)',flush=True);results[mode+'-matched']=report(post)
(P/'calibrate-result.json').write_text(json.dumps(dict(results=results,scope='Matched physical 80ms grid; frozen score is max-other four-way softmax, not full vocab posterior. Learned arms fit same 384 updates, same FIT rows; dense cue models use larger FIT subset, only descriptive.'),indent=2)+'\n')
