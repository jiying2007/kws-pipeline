"""Fixed whole-context paired curriculum with old TRAIN posterior retention."""
import json,hashlib,collections,sys,time
from pathlib import Path
import numpy as np,torch
from torch import nn
P=Path(__file__).resolve().parent;R=P.parent;V=R/'v1322_readout'
sys.path.append(str(R/'v1321_sequence'))
from student import collapse,sequence_matches
J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
def edit(a,b):
 d=list(range(len(b)+1))
 for x in a:
  e=[d[0]+1]
  for j,y in enumerate(b):e.append(min(d[j+1]+1,e[-1]+1,d[j]+(x!=y)))
  d=e
 return d[-1]
def pairlist(rr):
 groups=collections.defaultdict(list)
 for r in rr:groups[r['pair'],r['condition']].append(r)
 pairs=list(groups.values());
 if not all(len(g)==2 and {r['role']for r in g}=={0,1}for g in pairs):raise ValueError('incomplete pairs')
 return pairs
def check_set(rr):
 for r in rr:
  assert len(r['y'])==len(r['alt']) and sum(a!=b for a,b in zip(r['y'],r['alt']))==1
def main():
 torch.set_num_threads(2);torch.set_num_interop_threads(1)
 prior=J(V/'readout-receipt.json')['results'];oldfeat=J(V/'feature-receipt.json');newfeat=J(P/'feature-receipt.json');other=R/'v1322_new_board';otherfeat=J(other/'feature-receipt.json')
 caches={k:np.load(p/'features.npz')for k,p in [('old',V),('new',P),('reg',other)]}
 for k,p,d in [('old',V,oldfeat),('new',P,newfeat),('reg',other,otherfeat)]:assert sha(p/'features.npz')==d['archive_sha']
 cache_receipt={'old':{(r['split'],r['key']):r for r in oldfeat['rows']},'new':{(r['split'],r['key']):r for r in newfeat['rows']},'reg':{(r['split'],r['key']):r for r in otherfeat['rows']}}
 vocab=torch.load(V/'w2v_hidden12-model.pt',weights_only=False)['vocab'];idx={v:i for i,v in enumerate(vocab)}
 def path(p):return [idx[x.rstrip('012')]for x in p]
 datasets={}
 def read(folder,cache_kind,cache_split,name,srcsplit=None):
  d=J(folder/'design.json');f={x['family']:x for x in d['families']};b=J(folder/'board.json')
  rr=[r for r in b['rows']if r['arm']=='original'and(srcsplit is None or r['split']==srcsplit)]
  for r in rr:
   k=r['key'];r['feature_key']=cache_split+':'+k; r['cache_kind']=cache_kind;r['dataset']=name
   r['y']=path(r['phones']);r['body_ids']=path(r['parts'][r['body_index']]);r['foil_ids']=path(f[r['family']]['phones'][1-r['role']]);parts=r['parts'];r['alt']=path(sum(parts[:r['body_index']]+[f[r['family']]['phones'][1-r['role']]]+parts[r['body_index']+1:],[]))
   m=cache_receipt[cache_kind][cache_split,k];assert m['pcm_sha']==r['pcm_sha']
   assert m['frames']>=len(r['y'])+sum(a==b for a,b in zip(r['y'],r['y'][1:]))
   r['feature_sha']=m['feature_sha']
  check_set(rr);datasets[name]=rr
 read(R/'v1320_grounded','old','train','base');read(R/'v1321_sequence','old','check','old_check');read(other,'reg','new','v1322_check')
 read(R/'v1321_transfer_pilot','old','transfer','transfer')
 for s in ('onset','full','control','held'):read(P,'new','new',s,s)
 assert {k:len(v)for k,v in datasets.items()}==dict(base=192,old_check=128,v1322_check=80,transfer=96,onset=64,full=64,control=64,held=64)
 train_q={tuple(r['body_ids'])for k in ('base','onset','full','control')for r in datasets[k]};held_q={tuple(r['body_ids'])for r in datasets['held']};assert not train_q&held_q
 assert not {r['source']for r in datasets['held']}&{r['source']for k in ('base','onset','full','control')for r in datasets[k]}
 allq=sorted(held_q)
 # The eight held queries may not be a true substring of any other held sentence (nominal labels).
 for r in datasets['held']:
  assert all(not any(tuple(r['y'][i:i+len(q)])==q for i in range(len(r['y'])-len(q)+1))for q in allq if q!=tuple(r['body_ids']))
 pb,po,pf,pc=(pairlist(datasets[s])for s in ('base','onset','full','control'));assert len(po)==len(pf)==len(pc)==32
 # align all source pairs by family within split, source root/voice, carrier, condition
 def pairkey(group):
  r=group[0];return (r['family']%2,r['source'],r['carrier'],r['condition'])
 po,pf,pc=map(lambda a:sorted(a,key=pairkey),(po,pf,pc));assert [pairkey(x)for x in po]==[pairkey(x)for x in pc]==[pairkey(x)for x in pf]
 rng=np.random.default_rng(1324);schedule=[(rng.choice(len(pb),4,replace=False).tolist(),int(rng.integers(len(po))),int(rng.integers(len(pf))))for _ in range(256)]
 (P/'schedule.json').write_text(json.dumps(schedule)+'\n')
 results={}
 for arm in ('w2v_hidden6','w2v_hidden12'):
  ck=V/(arm+'-model.pt');assert sha(ck)==prior[arm]['model_sha'];c=torch.load(ck,weights_only=False);mu,sd=c['mu'],c['sd'];F={}
  for k,rr in datasets.items():
   for r in rr:
    a=caches[r['cache_kind']][r['feature_key']+'|'+arm];assert H(a)==r['feature_sha'][arm];F[k,r['key']]=(a-mu)/sd
  teacher=nn.Linear(len(mu),len(vocab));teacher.load_state_dict(c['state']);teacher.requires_grad_(False).eval()
  for tr in ('frozen','base','control','full','control_kd','full_kd','full_mid','full_kd_mid'):
   m=nn.Linear(len(mu),len(vocab));m.load_state_dict(c['state']);opt=torch.optim.AdamW(m.parameters(),lr=.0005,weight_decay=.01);losses=[];t0=time.monotonic()
   if tr.endswith('_mid'):
    other_model=P/(arm+'-'+tr[:-4]+'-model.pt');other_state=torch.load(other_model,weights_only=False)['state'];m.load_state_dict({k:0.5*c['state'][k]+0.5*other_state[k]for k in c['state']})
   elif tr!='frozen':
    for bi,ni,ti in schedule:
     rr=sum([pb[i]for i in (bi if tr=='base'else bi[:2])],[])
     if tr!='base':rr+=po[ni]+(pf if tr.startswith('full')else pc)[ti]
     f=[F[r['dataset'],r['key']]for r in rr];il=torch.tensor([len(x)for x in f]);tl=torch.tensor([len(r['y'])for r in rr]);batch=torch.zeros(len(f),max(il).item(),len(mu))
     for j,x in enumerate(f):batch[j,:len(x)]=torch.from_numpy(x)
     y=torch.tensor(sum([r['y']for r in rr],[]));l=m(batch).log_softmax(-1).transpose(0,1)
     q=nn.functional.ctc_loss(l,y,il,tl,blank=0,reduction='none',zero_infinity=False);loss=(q/tl).mean()
     if tr.endswith('_kd'):
      with torch.no_grad():t=teacher(batch[:4]).log_softmax(-1)
      p=t.exp();kl=(p*(t-l[:,:4].transpose(0,1))).sum(-1);keep=torch.arange(batch.shape[1])[None,:]<il[:4,None];loss=loss+2.*kl[keep].mean()
     assert torch.isfinite(loss)
     opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step();losses.append(float(loss.detach()))
   label=arm+'-'+tr;m.eval();model=P/(label+'-model.pt');torch.save(dict(state=m.state_dict(),mu=mu,sd=sd,vocab=vocab,arm=arm,train=tr),model)
   result=dict(params=sum(p.numel()for p in m.parameters()),initial_sha=sha(ck),model_sha=sha(model),updates=len(losses),loss_last=None if not losses else float(np.mean(losses[-32:])),fit_seconds=time.monotonic()-t0,rows={});post={}
   if tr.endswith('_mid'):result['mix_parent_sha']=sha(other_model)
   with torch.inference_mode():
    for split,rr in datasets.items():
     vals=[]
     for r in rr:
      a=F[split,r['key']];l=m(torch.from_numpy(a)).log_softmax(-1);pr=l.numpy();pp=collapse(pr.argmax(1));v=[x[0]for x in pp];own=sequence_matches(pp,r['body_ids']);foil=sequence_matches(pp,r['foil_ids']);other_count=sum(len(sequence_matches(pp,list(q)))for q in allq if q!=tuple(r['body_ids'])) if split=='held'else sum(len(sequence_matches(pp,list(q)))for q in allq if not any(tuple(r['y'][i:i+len(q)])==q for i in range(len(r['y'])-len(q)+1)))
      center=200+320*np.arange(len(pr)); lo,hi=r['body_interval'];loc=collapse(pr[(center>=lo-1280)&(center<hi+1280)].argmax(1));lv=[x[0]for x in loc]
      loss=lambda q:float(nn.functional.ctc_loss(l[:,None],torch.tensor(q),torch.tensor([len(l)]),torch.tensor([len(q)]),blank=0,reduction='sum'))
      vals.append(dict(key=r['key'],voice_new=r.get('voice_new'),carrier_new=r.get('carrier_new'),root=r['root'],condition=r['condition'],family=r['family'],pair=r['pair'],role=r['role'],support=r.get('support'),unique=len(own)==1 and not foil,body=len(own),foil=len(foil),foreign=other_count,exact=v==r['y'],edits=edit(v,r['y']),ref=len(r['y']),relative=loss(r['y'])<loss(r['alt']),onset_present=r['body_ids'][0]in lv,tail_present=bool(sequence_matches(loc,r['body_ids'][1:])),post_sha=H(pr)))
      post[split+':'+r['key']]=pr
     result['rows'][split]=vals
     if split=='base':
      # Measure retention KL over all old TRAIN frames, not only mini-batch fit values.
      total=0.;count=0
      for r in rr:
       a=torch.from_numpy(F[split,r['key']]);t=teacher(a).log_softmax(-1);l=m(a).log_softmax(-1);total+=float((t.exp()*(t-l)).sum());count+=len(a)
      result['old_train_forward_kl']=total/count
   np.savez_compressed(P/(label+'-post.npz'),**post);results[label]=result
   (P/'receipt.json').write_text(json.dumps(dict(results=results,scope='Warm-start fixed offline representations, same old normalization and schedule. Both arms 2 base+1 onset+1 tail pair; retention uses old TRAIN frames only. Held, old CHECK and TRANSFER evaluation only. No physical event claims.'),indent=2)+'\n')
   print(label,'held',sum(r['unique']for r in result['rows']['held']),'foreign',sum(r['foreign']for r in result['rows']['held']),flush=True)
if __name__=='__main__':main()
