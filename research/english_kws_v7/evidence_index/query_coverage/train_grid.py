"""Matched endpoint versus grid negatives, new 39-phone positive vocabulary.
Only TRAIN admissions, no reused seam duplicate. Negative utterance and query identical
across modes; only the 4 negative window endpoints per pair instance change."""
import json,sys,collections,hashlib,time
from pathlib import Path
import numpy as np,torch
from torch.nn.functional import softplus
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'v1347_reciprocal'))
from cache import load_encoder,encode,extract,sha,H
from head import Head,windows,WINDOW
from train import ids,padq
from loss import balanced,reciprocal
from render import C
J=lambda p:json.loads(p.read_text())
def contains(seq,q):return any(seq[i:i+len(q)]==q for i in range(len(seq)-len(q)+1))
def complete(r,role):
 pre,pp,post,po=C[r['split']][r['carrier']]
 return ids(pp.replace('|',' ').split()+r['qs'][role]+po.split())
def main():
 torch.set_num_threads(2);torch.set_num_interop_threads(1)
 d=J(P/'manifest.json');a=P/'audio.npz'
 if sha(a)!=d['audio_sha']:raise ValueError('PCM archive')
 Z=np.load(a);D=collections.defaultdict(dict);X={};meta=[]
 enc,mu,sd,esh=load_encoder('baseline')
 for r in d['rows']:
  if not r['admitted_train']:continue
  k=r['pair'],r['condition'],r['role'];y=Z[r['key']]
  if H(y)!=r['pcm_sha']:raise ValueError('PCM hash')
  h=encode(enc,mu,sd,extract(y));X[k]=h;D[r['pair']][r['condition'],r['role']]=r;meta.append(dict(pair=r['pair'],condition=r['condition'],role=r['role'],pcm_sha=r['pcm_sha'],hidden_sha=H(h)))
  if len(meta)%256==0:print('cached',len(meta),flush=True)
 ar=np.concatenate(list(X.values()));hm=ar.mean(0);hs=np.maximum(ar.std(0),1e-4);del ar
 for k in X:X[k]=(X[k]-hm)/hs
 roots={root:[p for p,r in D.items()if r['clean',0]['root']==root]for root in ('piper','kitten')}
 query={p:[ids(q)for q in r['clean',0]['qs']]for p,r in D.items()};seq={p:[complete(r['clean',0],i)for i in (0,1)]for p,r in D.items()};known=sorted(set(q for Q in query.values()for q in Q))
 if len(set(i for Q in query.values()for q in Q for i in q))!=39:raise ValueError('positive query inventory')
 neg={p:[q for q in D if D[p]['clean',0]['family']!=D[q]['clean',0]['family'] and all(not contains(s,k)for s in seq[q]for k in query[p])]for p in D}
 others={p:[q for q in known if all(not contains(s,q)for s in seq[p])]for p in D}
 rng=np.random.default_rng(1350);S=[]
 # guarantee every admitted pair sampled at least once, then balanced random.
 orders={r:list(rng.permutation(v))for r,v in roots.items()};used=collections.Counter()
 for step in range(768):
  batch=[]
  for i in range(8):
   root=('piper','kitten')[i%2];p=int(orders[root][used[root]%len(orders[root])]);used[root]+=1;c=('clean','white5')[int(rng.integers(2))];q=int(rng.choice(neg[p]));o=others[p][int(rng.integers(len(others[p])))]
   Q=query[p];l=max(map(len,Q));es=[]
   for role in (0,1):
    h=X[q,c,role];g=np.arange(max(8,l),len(h)+1,4,dtype=int);es.append([int(rng.choice(g)),int(rng.choice(g))])
   batch.append([p,c,q,list(o),es])
  S.append(batch)
 (P/'schedule.json').write_text(json.dumps(S,separators=(',',':'))+'\n')
 (P/'hidden-receipt.json').write_text(json.dumps(dict(source_sha=esh,mean=hm.tolist(),std=hs.tolist(),rows=meta),separators=(',',':'))+'\n')
 # Actual admitted positive query exposure per head.
 ex=collections.Counter()
 for batch in S:
  for p,*_ in batch:
   for q in query[p]:ex.update(q)
 if len(ex)!=39:raise ValueError('schedule coverage')
 for arm in ('endpoint','grid'):
  torch.manual_seed(1350);m=Head();opt=torch.optim.AdamW(m.parameters(),lr=.001);start=time.monotonic();L=[];stat=collections.Counter()
  for step,batch in enumerate(S):
   pos=[];negative=[]
   def add(dst,h,e,q):
    a,v=windows(h,[min(len(h),e)])
    if v.sum()<len(q):raise ValueError('geometry')
    dst.append((a[0],v[0],padq(q),len(q)))
   for p,c,n,o,es in batch:
    Q=query[p];e=D[p][c,0]['common_end'];ne=D[n][c,0]['common_end']
    for role in (0,1):
     h=X[p,c,role];nh=X[n,c,role]
     for j,q in enumerate(Q):
      add(pos,h,e,q);add(negative,nh,ne if arm=='endpoint'else es[role][j],q);stat['nonintent']+=1
     add(negative,h,e,o);stat['other_query']+=1
    stat['pairs']+=1
   def run(z):
    a,b,q,l=zip(*z);return m(torch.tensor(np.array(a)),torch.tensor(np.array(b)),torch.tensor(q),torch.tensor(l))
   z=run(pos).reshape(-1,2,2);n=run(negative);loss=balanced(z)+.5*reciprocal(z)+.5*softplus(n).mean()
   opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step();L.append(float(loss.detach()))
   if (step+1)%128==0:print(arm,step+1,np.mean(L[-32:]),round(time.monotonic()-start,1),flush=True)
  f=P/(arm+'-head.pt');torch.save(m.state_dict(),f)
  (P/(arm+'-fit.json')).write_text(json.dumps(dict(head_sha=sha(f),encoder_sha=esh,params=sum(p.numel()for p in m.parameters()),updates=len(S),counts=stat,positive_query_occurrences=dict(ex),manifest_sha=sha(P/'manifest.json'),schedule_sha=sha(P/'schedule.json'),hidden_sha=sha(P/'hidden-receipt.json'),seconds=time.monotonic()-start),indent=2)+'\n')
if __name__=='__main__':main()
