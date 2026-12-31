"""Three matched causal phone CTC arms; teacher only weights exposed V1320 TRAIN."""
import json,hashlib,collections,time
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.nn import functional as Fnn
from student import features,Model,collapse,sequence_matches
P=Path(__file__).resolve().parent;R=P.parent/'v1320_grounded';J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
torch.set_num_threads(2);torch.set_num_interop_threads(1)
T=J(R/'board.json');Z=np.load(R/'audio.npz');assert sha(R/'audio.npz')==T['archive_sha'];teacher=J(P/'train-teacher-receipt.json');Q={r['key']:r for r in teacher['rows']};Trows=[r for r in T['rows']if r['arm']=='original'];assert len(Trows)==len(Q)==192
D=J(P/'board.json');ZZ=np.load(P/'audio.npz');assert sha(P/'audio.npz')==D['archive_sha'];Crows=D['rows'];assert len(Crows)==128 and all(r['arm']=='original'for r in Crows)
assert not {r['source']for r in Trows}&{r['source']for r in Crows}
def phone(p):return p.rstrip('012')
vocab=['<blank>']+sorted({phone(p)for r in Trows for p in r['phones']});idx={p:i for i,p in enumerate(vocab)}
def path(p):return [idx[phone(x)]for x in p]
F={}
for name,rr,cache in [('train',Trows,Z),('check',Crows,ZZ)]:
 for r in rr:
  x=cache[r['key']];assert H(x)==r['pcm_sha'];a,t=features(x);target=path(r['phones']);body=r['parts'][r['body_index']]
  fam=J((R if name=='train'else P)/'design.json')['families'][r['family']];foil=fam['phones'][1-r['role']]
  p=r['parts'];alt=path(sum(p[:r['body_index']]+[foil]+p[r['body_index']+1:],[]))
  assert len(target)==len(alt)and sum(a!=b for a,b in zip(target,alt))==1;assert len(a)>=len(target)+sum(a==b for a,b in zip(target,target[1:]))
  F[name,r['key']]=dict(x=a,t=t,y=target,alt=alt,body=path(body),foil=path(foil))
mu=np.concatenate([F['train',r['key']]['x']for r in Trows]).mean(0);sd=np.concatenate([F['train',r['key']]['x']for r in Trows]).std(0).clip(.1,None)
for q in F.values():q['x']=(q['x']-mu)/sd
pairs=collections.defaultdict(dict)
for r in Trows:
 q=Q[r['key']];assert q['pcm_sha']==r['pcm_sha'];g=pairs[r['pair'],r['condition']];g[r['role']]=r
assert all(set(v)=={0,1} and Q[v[0]['key']]['pair_weight']==Q[v[1]['key']]['pair_weight']for v in pairs.values())
pairlist=[list(v.values())for v in pairs.values()]
def batch(rr):
 f=[F['train',r['key']]for r in rr];n=max(len(q['x'])for q in f);x=np.zeros((len(rr),n,40),np.float32)
 for i,q in enumerate(f):x[i,:len(q['x'])]=q['x']
 y=torch.tensor(sum([q['y']for q in f],[]),dtype=torch.long);alt=torch.tensor(sum([q['alt']for q in f],[]),dtype=torch.long)
 return torch.from_numpy(x),y,alt,torch.tensor([len(q['x'])for q in f]),torch.tensor([len(q['y'])for q in f]),torch.tensor([Q[r['key']]['pair_weight']for r in rr])
def evalset(m,rr,name):
 out=[];posterior={}
 with torch.inference_mode():
  for r in rr:
   q=F[name,r['key']];l=m(torch.from_numpy(q['x'][None])).log_softmax(-1)[0];pr=l.numpy();t=q['t'];p=collapse(pr.argmax(1));v=[a for a,b in p];body=sequence_matches(p,q['body']);foil=sequence_matches(p,q['foil']);end=r['body_interval'][1]
   # all detections are free greedy full-stream phone matches; no oracle selected scan window.
   timely=[int(t[i]-end)for i in body if 0<=t[i]-end<=8000];early=[int(t[i]-end)for i in body if t[i]<end]
   l0=nn.functional.ctc_loss(l[:,None],torch.tensor(q['y']),torch.tensor([len(l)]),torch.tensor([len(q['y'])]),blank=0,reduction='sum');l1=nn.functional.ctc_loss(l[:,None],torch.tensor(q['alt']),torch.tensor([len(l)]),torch.tensor([len(q['alt'])]),blank=0,reduction='sum')
   # check absolute full probability not just ranking.
   out.append(dict(key=r['key'],root=r['root'],family=r['family'],role=r['role'],condition=r['condition'],exact=v==q['y'],body=bool(body),foil=bool(foil),unique_body=len(body)==1 and not foil,timely=bool(timely)and not foil,early=len(early),latency_ms=None if not timely else min(timely)/16,relative=bool(l0<l1),margin=float(l1-l0),blank_rate=float(np.mean(pr.argmax(1)==0)),nonblank_count=len(v),open_phones=[vocab[a]for a in v],body_event_releases=[int(t[i])for i in body],foil_event_releases=[int(t[i])for i in foil],posterior_sha=H(pr),full_nll=float(l0)))
   posterior[r['key']]=pr
 return out,posterior
results={}
for arm in ('blank_weighted','blank_weighted_pair'):
 torch.manual_seed(1321);m=Model(len(vocab));
 with torch.no_grad():m.out.bias[0]+=2.5
 opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01);rng=np.random.default_rng(1321);steps=512;losses=[]
 for step in range(steps):
  rr=sum([pairlist[i]for i in rng.choice(len(pairlist),4,replace=False)],[]);x,y,alt,ilen,tlen,w=batch(rr);l=m(x).log_softmax(-1).transpose(0,1);a=nn.functional.ctc_loss(l,y,ilen,tlen,blank=0,reduction='none',zero_infinity=False);b=nn.functional.ctc_loss(l,alt,ilen,tlen,blank=0,reduction='none',zero_infinity=False)
  if arm=='blank_prior':w=torch.ones_like(w)
  loss=a/tlen
  if arm=='blank_weighted_pair':loss=loss+.2*nn.functional.softplus(.5+a-b)
  loss=(loss*w).sum()/w.sum();assert torch.isfinite(loss);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step();losses.append(float(loss.detach()))
  if (step+1)%128==0:print(arm,step+1,float(np.mean(losses[-32:])),flush=True)
 tr,tp=evalset(m,Trows,'train');te,ep=evalset(m,Crows,'check')
 torch.save(dict(state=m.state_dict(),mu=mu,sd=sd,vocab=vocab),P/(arm+'-model.pt'))
 np.savez_compressed(P/(arm+'-check-post.npz'),**ep);np.savez_compressed(P/(arm+'-train-post.npz'),**tp)
 results[arm]=dict(params=sum(p.numel()for p in m.parameters()),updates=steps,loss_last=float(np.mean(losses[-32:])),train=tr,check=te,model_sha=sha(P/(arm+'-model.pt')))
 print(arm,'train',sum(r['unique_body']for r in tr),'check',sum(r['unique_body']for r in te),'timely',sum(r['timely']for r in te),flush=True)
(P/'blank-weighted-receipt.json').write_text(json.dumps(dict(results=results,vocab=vocab,scope='Post-exposure diagnostic on TRAIN only: same +2.5 blank initialization, teacher weighting and pair loss matched, fixed same 512 steps and schedule; CHECK already exposed, no promotion. Fit normalization TRAIN only, no threshold. Free greedy CTC whole-body exact match on independent full check; timestamp only used offline to count timely/early. Synthetic diagnostic not product FAR.'),indent=2)+'\n')
