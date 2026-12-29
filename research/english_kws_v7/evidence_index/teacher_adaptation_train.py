import json,hashlib,time,sys,ctypes as C
from pathlib import Path
import numpy as np,torch,torch.nn.functional as F
sys.path[:0]=['v1134/public']
from ipa_contract import canonical_ipa,target_ipa
from teacher_residual import Residual
P=Path('/tmp/v1268_teacher');J=lambda p:json.load(open(p));sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
R=J(P/'train-receipt.json');rows=R['rows'];assert sha(P/'train-hidden.npz')==R['hidden_sha'] and sha(P/'train-logp.npz')==R['post_sha'];X=dict(np.load(P/'train-hidden.npz'));Y=dict(np.load(P/'train-logp.npz'))
V={x.rsplit(' ',1)[0]:int(x.rsplit(' ',1)[1])for x in Path('v1134/assets/tokens.txt').read_text().splitlines()};IPA=J('v1095/plan.json')['phone_map']['ipa'];E=V['▁'];enc=lambda q:tuple(V[c]for c in canonical_ipa(target_ipa(q,IPA),True))
D=J('v1254_corpus/design.json');look={}
for src in D['sources']['train']:
 for a in J(Path('v1254_corpus')/src/'report.json')['rows']:look[a['sha']]=a
torch.set_num_threads(2);torch.set_num_interop_threads(1)
def path_score(lp,paths,ids,lengths):
 # Same scoring convention as frozen evaluator: best of exact path with or without leading ▁.
 def ctc(pre):
  pp=[((E,)+q)if pre else q for q in paths];tl=torch.tensor([len(q)for q in pp],dtype=torch.long);target=torch.tensor([v for q in pp for v in q],dtype=torch.long)
  return F.ctc_loss(lp[ids].transpose(0,1),target,torch.tensor([lengths[j]for j in ids]),tl,blank=0,reduction='none',zero_infinity=False)
 z=torch.minimum(ctc(False),ctc(True))/torch.tensor([len(q)for q in paths]);assert torch.isfinite(z).all()
 return -z
# Clean teacher sequence contrasts from exact same clean clip, not aligned across noise.
opts={};clean_prob={};qualified_local=0
for i,r in enumerate(rows):
 q=enc(r['path']);a=look.get(r['clean_sha']);path=[q] if a is None else [enc(x)for x in a['paths']];role=0 if a is None else a['role'];assert path[role]==q;opts[i]=(path,role)
 if a is not None and r['support']:
  z=torch.tensor(Y[str(i)+'|clean'][None]);s=path_score(z,path,[0]*len(path),[z.shape[1]])
  if int(s.argmax())==role and torch.isfinite(s).all():clean_prob[i]=torch.softmax(s/.5,0);qualified_local+=1
norm={}
for kind,data in [('hidden',X),('logit',Y)]:
 x=np.concatenate([v for v in data.values()],0).astype(np.float64);mu=x.mean(0);sd=np.maximum(x.std(0),1e-4);n=(torch.tensor(mu,dtype=torch.float32),torch.tensor(sd,dtype=torch.float32));norm[kind]=n;np.savez_compressed(P/(kind+'-norm.npz'),mean=n[0].numpy(),std=n[1].numpy());del x
wide={s:[i for i,m in enumerate(rows)if m['kind']=='wide'and m['source']==s]for s in ('piper-222','little-92')};rng=np.random.default_rng(126802);schedule={}
for l in 'AB':
 loc=[i for i,m in enumerate(rows)if m['kind']==l];groups=sorted(set(rows[i]['group']for i in loc));schedule[l]=[list(map(int,np.concatenate([rng.choice(wide[s],8,replace=False)for s in sorted(wide)]+[[i for i in loc if rows[i]['group']==int(g)]])))for g in rng.choice(groups,192)]
 assert all(len(x)==24 for x in schedule[l])
(P/'train-freeze.json').write_text(json.dumps(dict(scope='3 matched independent arms A/B: logit hard, hidden hard, hidden sequence teacher. Zero-init residual on full frozen ZIPA, no teacher-student frame alignment across noise. Known ordinary qualified role exact paths and clean identical-input KL anchor. Clean teacher sequence KD only when clean teacher ranks qualified role highest, temperature .5, not open posterior. Equal schedule and budget; stage not product.',schedule=schedule,steps=192,qualified_clean_local=qualified_local,temperature=.5,margin=.2,margin_weight=.25,clean_anchor_weight=.5,sequence_weight=.5,lr=.0007,train_receipt_sha=sha(P/'train-receipt.json')),indent=2)+'\n')
out={}
for kind,variant in [('logit','hard'),('hidden','hard'),('hidden','seq')]:
 for l in 'AB':
  torch.manual_seed(12680+ord(l));m=Residual(kind,*norm[kind]);opt=torch.optim.AdamW(m.parameters(),lr=.0007,weight_decay=.0001);hist=[];t0=time.monotonic();kd_count=0
  for step,ix in enumerate(schedule[l]):
   tags=['noise' if (j+step)%2 else 'clean'for j in range(len(ix))];keys=[str(i)+'|'+t for i,t in zip(ix,tags)];n=[len(Y[k])for k in keys];x=np.zeros((len(ix),max(n),1024),np.float32);y=np.zeros((len(ix),max(n),127),np.float32);mask=np.zeros((len(ix),max(n)),bool);paths=[];ids=[];role_groups=[]
   for j,(i,k,tag) in enumerate(zip(ix,keys,tags)):
    x[j,:n[j]]=X[k];y[j,:n[j]]=Y[k];mask[j,:n[j]]=tag=='clean'
    if rows[i]['support']:
     ps,role=opts[i];start=len(paths);paths+=ps;ids.extend([j]*len(ps));role_groups.append((start,len(ps),role,i,tag))
   xt=torch.tensor(x);yt=torch.tensor(y);lp=m(xt,yt);ctc=path_score(lp,paths,ids,n);hard=[];marg=[];kd=[]
   for st,num,role,i,tag in role_groups:
    z=ctc[st:st+num];hard.append(-z[role])
    if num>1:
     neg=torch.cat((z[:role],z[role+1:]));marg.append(F.relu(.2-z[role]+neg).mean())
     if variant=='seq'and i in clean_prob and tag=='noise':kd.append(F.kl_div(torch.log_softmax(z/.5,0),clean_prob[i],reduction='sum'));kd_count+=1
   loss0=torch.stack(hard).mean();margin=torch.stack(marg).mean()if marg else lp.sum()*0;anchor=F.kl_div(lp[mask],yt[mask].exp(),reduction='batchmean');seq=torch.stack(kd).mean()if kd else lp.sum()*0
   loss=loss0+.25*margin+.5*anchor+.5*seq;assert torch.isfinite(loss);opt.zero_grad();loss.backward();assert torch.isfinite(torch.nn.utils.clip_grad_norm_(m.parameters(),5));opt.step();hist.append([float(x.detach())for x in (loss0,margin,anchor,seq)])
   if (step+1)%64==0:print(l,kind,variant,step+1,np.mean(hist[-32:],0),flush=True)
  dest=P/(l+'-'+kind+'-'+variant+'.npz');np.savez_compressed(dest,**{k:v.detach().numpy()for k,v in m.state_dict().items()});out['|'.join((l,kind,variant))]=dict(sha=sha(dest),params=sum(v.numel()for v in m.parameters()),updates=len(hist),presentations=len(hist)*24,kd_count=kd_count,first=np.mean(hist[:32],0).tolist(),last=np.mean(hist[-32:],0).tolist(),seconds=time.monotonic()-t0);(P/'train-result.json').write_text(json.dumps(out,indent=2)+'\n')
