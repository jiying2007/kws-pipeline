"""Matched frozen-native head, intact versus physical body versus mixed TRAIN.
Never reads CAL or LOCKED audio. Equal schedule, shared seam-negative evidence.
The active endpoint is a research energy proxy, not a phoneme boundary."""
import sys,json,collections,hashlib,time
from pathlib import Path
import numpy as np,torch
from torch.nn.functional import softplus
P=Path(__file__).resolve().parent;R=P.parent;D=R/'v1348_owned_body'
sys.path[:0]=[str(R/'v1347_reciprocal'),str(D)]
from cache import load_encoder,encode,sha,H,extract
from head import Head,windows,MAXQ,PAD
from train import ids,padq
from loss import balanced,reciprocal
from extent import active
J=lambda p:json.loads(p.read_text())
def main():
 torch.set_num_threads(2);torch.set_num_interop_threads(1)
 d=J(D/'manifest.json');a=D/'audio.npz'
 if sha(a)!=d['audio_sha']:raise ValueError('archive')
 Z=np.load(a);groups=collections.defaultdict(dict)
 for r in d['rows']:
  if r['split']=='TRAIN':groups[r['pair']][r['mode'],r['role']]=r
 enc,mu,sd,esh=load_encoder('baseline')
 hidden={};endpoints={};receipts=[]
 for pair,rr in groups.items():
  raw={}
  for k,r in rr.items():
   y=Z[r['key']]
   if H(y)!=r['pcm_sha']:raise ValueError('PCM')
   raw[k]=y
  ends={'intact':max(rr['intact',i]['span'][1]for i in (0,1))}
  ends['splice']=max(rr['splice',i]['span'][0]+active(raw['splice',i][slice(*rr['splice',i]['span'])],-40)[1]for i in (0,1))
  ends['seam']=ends['splice']
  # No role-specific anchor. Both modes enforce same early-tail context (early before body).
  endpoints[pair]={mode:int(np.ceil(e/160))for mode,e in ends.items()}
  for mode in ('intact','splice','seam'):
   x=[raw[mode,i].astype(float)for i in (0,1)]
   ref=[raw['splice' if mode=='seam'else mode,i].astype(float)for i in (0,1)]
   if len(x[0])!=len(x[1]):raise ValueError('geometry')
   noise=np.random.default_rng(np.random.SeedSequence([1349,pair,0 if mode=='intact'else 1])).normal(size=len(x[0]));noise*=np.sqrt(np.mean(np.stack(ref)**2)/10**.5/np.mean(noise**2))
   gain=min(1.,32100/max(np.max(abs(y+v))for y in ref for v in (0,noise)))
   # seam keeps exactly the same white noise and gain as corresponding splice.
   for cond,n in [('clean',0),('white5',noise)]:
    for role,y in enumerate(x):
     v=np.rint((y+n)*gain).astype(np.int16);h=encode(enc,mu,sd,extract(v));hidden[pair,mode,cond,role]=h
     receipts.append(dict(pair=pair,mode=mode,cond=cond,role=role,pcm_sha=H(v),hidden_sha=H(h),noise_sha=None if cond=='clean'else H(noise),gain=gain))
  if pair%24==0:print('cache',pair,flush=True)
 # Train-only common normalization, one shared basis across all treatment arms.
 ar=np.concatenate(list(hidden.values()));hm=ar.mean(0);hs=np.maximum(ar.std(0),1e-4)
 for k,v in hidden.items():hidden[k]=(v-hm)/hs
 rng=np.random.default_rng(1349);roots={root:[p for p,r in groups.items()if r['intact',0]['root']==root]for root in ('piper','kitten')};known=sorted(set(ids(q)for rr in groups.values()for q in rr['intact',0]['qs']));schedule=[]
 for step in range(384):
  batch=[]
  for i in range(8):
   p=int(rng.choice(roots[('piper','kitten')[i%2]]));r=groups[p]['intact',0];Q=[ids(q)for q in r['qs']];other=[x for x in known if x not in Q];batch.append([p,('clean','white5')[int(rng.integers(2))],list(other[int(rng.integers(len(other)))]),int(rng.integers(2))])
  schedule.append(batch)
 (P/'schedule.json').write_text(json.dumps(schedule,separators=(',',':'))+'\n');(P/'features-receipt.json').write_text(json.dumps(dict(source_sha=esh,mean=hm.tolist(),std=hs.tolist(),endpoints=endpoints,rows=receipts),separators=(',',':'))+'\n')
 for arm in ('intact','splice','mixed'):
  torch.manual_seed(1349);m=Head();opt=torch.optim.AdamW(m.parameters(),lr=.001);start=time.monotonic();stats=collections.Counter();losses=[]
  for step,batch in enumerate(schedule):
   pos=[];neg=[]
   def add(dst,h,e,q):
    x,v=windows(h,[min(len(h),e)])
    if v.sum()<len(q):raise ValueError('short')
    dst.append((x[0],v[0],padq(q),len(q)))
   for pair,cond,other,coin in batch:
    mode=('intact','splice')[coin]if arm=='mixed'else arm;Q=[ids(q)for q in groups[pair]['intact',0]['qs']];e=endpoints[pair][mode];stats[mode]+=1
    for role in (0,1):
     h=hidden[pair,mode,cond,role]
     for q in Q:
      add(pos,h,e,q)
      # Erasure is byte-identical between roles; same negatives in all arms.
      add(neg,hidden[pair,'seam',cond,role],endpoints[pair]['seam'],q)
     add(neg,h,e,other)
   def run(z):
    a,b,c,d=zip(*z);return m(torch.tensor(np.array(a)),torch.tensor(np.array(b)),torch.tensor(c),torch.tensor(d))
   z=run(pos).reshape(-1,2,2);n=run(neg);loss=balanced(z)+.5*reciprocal(z)+.5*softplus(n).mean();opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();losses.append(float(loss.detach()))
   if (step+1)%128==0:print(arm,step+1, np.mean(losses[-32:]),flush=True)
  fp=P/(arm+'-head.pt');torch.save(m.state_dict(),fp);(P/(arm+'-fit.json')).write_text(json.dumps(dict(head_sha=sha(fp),encoder_sha=esh,params=sum(x.numel() for x in m.parameters()),updates=len(schedule),pair_instances=sum(stats.values()),modes=stats,manifest_sha=sha(D/'manifest.json'),schedule_sha=sha(P/'schedule.json'),features_sha=sha(P/'features-receipt.json'),seconds=time.monotonic()-start),indent=2)+'\n')
if __name__=='__main__':main()
