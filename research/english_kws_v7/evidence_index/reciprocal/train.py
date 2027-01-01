"""Actual paired 2x2 query training, same head/budget and root-balanced schedule."""
import sys,json,collections,time
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from head import Head,windows,MAXQ,PAD,WINDOW
from local_model import PHONES
from cache import J,sha,H
from loss import balanced,reciprocal
P=Path(__file__).resolve().parent
def ids(v):return tuple(PHONES.index(p.rstrip('012'))for p in v)
def padq(q):return list(q)+[PAD]*(MAXQ-len(q))
def main():
 arm=sys.argv[1];source=arm.rsplit('_',1)[0];mode=arm.rsplit('_',1)[1]
 if source not in ('baseline','point','geometry')or mode not in ('bce','recip'):raise ValueError('arm')
 torch.set_num_threads(2);torch.set_num_interop_threads(1);d=J(P/'manifest.json');rows=[r for r in d['rows']if r['split']=='TRAIN'];t=J(P/'hidden-receipt.json')[source];a=P/(source+'-train-hidden.npz')
 if sha(a)!=t['archive_sha']:raise ValueError('hidden archive')
 Z=np.load(a);meta={r['key']:r for r in t['rows']};X={};mu=np.array(t['mean'],np.float32);sd=np.array(t['std'],np.float32);D=collections.defaultdict(dict)
 for r in rows:
  k=r['key'];h=Z[k]
  if H(h)!=meta[k]['hidden_sha']or r['pcm_sha']!=meta[k]['pcm_sha']:raise ValueError('hidden/PCM')
  X[k]=(h-mu)/sd;D[r['pair'],r['condition']][r['role']]=r
 by=collections.defaultdict(list);known=sorted(set(ids(p)for r in rows for p in r['qs']))
 for k,v in D.items():
  if set(v)!={0,1}:raise ValueError('pair')
  if k[1]=='clean':by[v[0]['root']].append(k[0])
 rng=np.random.default_rng(1347);S=[]
 for step in range(512):
  batch=[]
  for i in range(8):
   root=('piper','kitten')[(step+i)%2];k=(int(rng.choice(by[root])),('clean','white5','white10')[int(rng.integers(3))]);r=D[k][0];q=[ids(x)for x in r['qs']]
   pool=[p for p in known if p not in q and not any(p[:len(x)]==x or x[:len(p)]==p for x in q)];other=pool[int(rng.integers(len(pool)))];batch.append((k,other))
  S.append(batch)
 sp=P/'schedule.json';stext=json.dumps(S,separators=(',',':'))+'\n'
 if sp.exists() and sp.read_text()!=stext:raise ValueError('schedule')
 if not sp.exists():sp.write_text(stext)
 torch.manual_seed(1347);m=Head();opt=torch.optim.AdamW(m.parameters(),lr=.001);losses=[];counts=collections.Counter();start=time.monotonic()
 for step,batch in enumerate(S):
  matrix_x=[];matrix_v=[];matrix_q=[];matrix_l=[];negx=[];negv=[];negq=[];negl=[]
  def add(x,v,q,l,h,e,p):
   if min(e,WINDOW)<len(p):return False
   a,b=windows(h,[e]);x.append(a[0]);v.append(b[0]);q.append(padq(p));l.append(len(p));return True
  for k,other in batch:
   rows0=D[k];r=rows0[0];query=[ids(x)for x in r['qs']];e=r['common_end'];early=r['common_early']
   for role in (0,1):
    h=X[rows0[role]['key']]
    for q in query:
     if not add(matrix_x,matrix_v,matrix_q,matrix_l,h,e,q):raise ValueError('matrix window')
     if early>=max(12,len(q)) and add(negx,negv,negq,negl,h,early,q):counts['early']+=1
    if add(negx,negv,negq,negl,h,e,other):counts['unrelated']+=1
   counts['pairs']+=1
  def run(x,v,q,l):return m(torch.tensor(np.asarray(x)),torch.tensor(np.asarray(v)),torch.tensor(q),torch.tensor(l))
  z=run(matrix_x,matrix_v,matrix_q,matrix_l).reshape(-1,2,2);n=run(negx,negv,negq,negl);b=balanced(z);openloss=F.softplus(n).mean();rec=reciprocal(z);loss=b+.5*openloss+(.5*rec if mode=='recip'else 0)
  opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step();losses.append([float(b.detach()),float(openloss.detach()),float(rec.detach())])
  if (step+1)%128==0:print(arm,step+1,np.mean(losses[-32:],0),round(time.monotonic()-start,1),flush=True)
 f=P/(arm+'-head.pt');torch.save(m.state_dict(),f);(P/(arm+'-fit.json')).write_text(json.dumps(dict(head_sha=sha(f),source_sha=t['source_sha'],head_params=sum(v.numel()for v in m.parameters()),updates=len(S),counts=counts,last32=np.mean(losses[-32:],0).tolist(),manifest_sha=sha(P/'manifest.json'),schedule_sha=sha(sp),hidden_sha=sha(a),seconds=time.monotonic()-start),indent=2)+'\n')
if __name__=='__main__':main()
