"""Equal-update CTC and clean-to-noise factor KD; prospective board not used for fit."""
import collections,hashlib,json,sys,time
from pathlib import Path
import numpy as np,torch
from torch import nn
P=Path(__file__).resolve().parent;R=P.parent;C=R/'v1324_context';V=R/'v1322_readout'
sys.path.insert(0,str(R/'v1321_sequence'));sys.path.insert(0,str(R/'v1324_sequence_bins'))
from student import collapse,sequence_matches
from sequence_mass_bins import partition
from factor_loss import reduce_factor
J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
def main():
 torch.set_num_threads(2);torch.set_num_interop_threads(1)
 proto=J(P/'protocol.json');oldrec=J(C/'receipt.json')['results'];arm='w2v_hidden12';init=C/(arm+'-full-model.pt');ck=torch.load(init,weights_only=False)
 if sha(init)!=oldrec[arm+'-full']['model_sha']:raise ValueError('initial hash')
 vocab,mu,sd=ck['vocab'],ck['mu'],ck['sd'];idx={v:i for i,v in enumerate(vocab)};path=lambda p:[idx[x.rstrip('012')]for x in p]
 cache={};maps={}
 for cache_id,folder in [('old',V),('context',C),('fresh',P)]:
  f=J(folder/'feature-receipt.json');assert sha(folder/'features.npz')==f['archive_sha']
  cache[cache_id]=np.load(folder/'features.npz');maps[cache_id]={(r['split'],r['key']):r for r in f['rows']}
 sets=collections.defaultdict(list);F={}
 def add(folder,rr,s,cache_id,cache_split):
  fam={r['family']:r for r in J(folder/'design.json')['families']}
  for r in rr:
   r=dict(r);i=r['body_index'];parts=r['parts'];r['y']=path(r['phones']);r['body_ids']=path(parts[i]);r['foil_ids']=path(fam[r['family']]['phones'][1-r['role']]);r['alt']=path(sum(parts[:i]+[fam[r['family']]['phones'][1-r['role']]]+parts[i+1:],[]));r['dataset']=s
   assert len(r['y'])==len(r['alt']) and sum(a!=b for a,b in zip(r['y'],r['alt']))==1
   m=maps[cache_id][cache_split,r['key']];a=cache[cache_id][cache_split+':'+r['key']+'|'+arm]
   if H(a)!=m['feature_sha'][arm] or m['pcm_sha']!=r['pcm_sha'] or len(a)!=m['frames']:raise ValueError('feature integrity')
   F[s,r['key']]=torch.from_numpy((a-mu)/sd);sets[s].append(r)
 for folder,s,cache_id,csp,split in [(R/'v1320_grounded','base','old','train',None),(R/'v1321_transfer_pilot','transfer','old','transfer',None),(C,'onset','context','new','onset'),(C,'full','context','new','full'),(C,'control','context','new','control'),(C,'prior_held','context','new','held')]:
  rs=[r for r in J(folder/'board.json')['rows']if r['arm']=='original'and (split is None or r['split']==split)]
  add(folder,rs,s,cache_id,csp)
 for s in ('base','onset','full','held'):
  rs=[r for r in J(P/'board.json')['rows']if r['split']==s]
  add(P if s=='held' else R/'v1320_grounded' if s=='base'else C,rs,s,'fresh','new')
 assert {k:len(v)for k,v in sets.items()}==dict(base=288,transfer=96,onset=96,full=96,control=64,prior_held=64,held=96)
 train=('base','onset','full');query=sorted({tuple(r['body_ids'])for r in sets['held']});oldquery=sorted({tuple(r['body_ids'])for r in sets['prior_held']})
 for s in train:
  for r in sets[s]:
   assert not any(tuple(r['y'][i:i+len(q)])==q for q in query for i in range(len(r['y'])-len(q)+1))
 def groups(s):
  g=collections.defaultdict(dict)
  for r in sets[s]:
   key=(r['role'],r['condition']);assert key not in g[r['pair']];g[r['pair']][key]=r
  if any(set(x)!={(i,c)for i in (0,1)for c in ('clean','5dB','white')}for x in g.values()):raise ValueError('train group')
  return [g[k]for k in sorted(g)]
 gp={s:groups(s)for s in train};assert len(gp['base'])==48 and len(gp['onset'])==len(gp['full'])==16
 # Cache teachers from strictly TRAIN rows; no fitting on old transfer/held.
 p12=np.load(C/'w2v_hidden12-frozen-post.npz');p6=np.load(C/'w2v_hidden6-frozen-post.npz');pfull=np.load(C/'w2v_hidden12-full-post.npz')
 recs={a:{(s,r['key']):r for s in train for r in oldrec[a]['rows'][s]}for a in ('w2v_hidden12-frozen','w2v_hidden6-frozen','w2v_hidden12-full')}
 def get(a,s,r):
  p={'w2v_hidden12-frozen':p12,'w2v_hidden6-frozen':p6,'w2v_hidden12-full':pfull}[a][s+':'+r['key']]
  if H(p)!=recs[a][s,r['key']]['post_sha'] or len(p)!=len(F[s,r['key']]):raise ValueError('teacher drift')
  return p
 T={};G={};R12={};R6={};gate_summary={}
 for s in train:
  gs=[]
  for g in gp[s]:
   for role in (0,1):
    c=g[role,'clean'];a='w2v_hidden12-frozen'if s=='base'else'w2v_hidden12-full';t=get(a,s,c);m=recs[a][s,c['key']];b=partition(t,c['y'],c['alt']);ok=bool(m['unique'] and not m['foil'] and b['ref']>=.1 and b['conditional']>=.9)
    gs.append(ok)
    for cond in ('5dB','white'):
     n=g[role,cond];assert len(F[s,n['key']])==len(t)
     if cond=='white':assert n['original_clean']==c['key']
     G[s,n['key']]=ok;T[s,n['key']]=torch.from_numpy(t)
    if s=='base':
     for cond in ('clean','5dB'):
      n=g[role,cond];R12[s,n['key']]=torch.from_numpy(get('w2v_hidden12-frozen',s,n));R6[s,n['key']]=torch.from_numpy(get('w2v_hidden6-frozen',s,n))
  gate_summary[s]=dict(eligible=sum(gs),total=len(gs))
 print('gate',gate_summary,flush=True)
 rng=np.random.default_rng(proto['seed']);schedule=[(rng.choice(48,2,replace=False).tolist(),int(rng.integers(16)),int(rng.integers(16)))for _ in range(proto['steps'])]
 (P/'schedule.json').write_text(json.dumps(schedule)+'\n')
 results={}
 for name in ('frozen12','prior_full',*proto['arms']):
  m=nn.Linear(len(mu),len(vocab));m.load_state_dict(torch.load(C/'w2v_hidden12-frozen-model.pt',weights_only=False)['state']if name=='frozen12' else ck['state']);opt=torch.optim.AdamW(m.parameters(),lr=proto['lr'],weight_decay=.01)
  losses=[];retvals=[];factorvals=[];counts=[];start=time.monotonic()
  if name in proto['arms']:
   for bi,ni,ti in schedule:
    gs=[gp['base'][k]for k in bi]+[gp['onset'][ni],gp['full'][ti]]
    rr=[g[i,c]for g in gs for i in (0,1)for c in ('clean','5dB','white')]
    f=[F[r['dataset'],r['key']]for r in rr];il=torch.tensor([len(x)for x in f]);tl=torch.tensor([len(r['y'])for r in rr]);batch=torch.zeros(len(f),max(il).item(),len(mu))
    for j,x in enumerate(f):batch[j,:len(x)]=x
    y=torch.tensor(sum([r['y']for r in rr],[]));l=m(batch).log_softmax(-1);q=nn.functional.ctc_loss(l.transpose(0,1),y,il,tl,blank=0,reduction='none',zero_infinity=False);loss=(q/tl).mean();ret=loss*0;fact=loss*0
    if name!='label':
     rt=R6 if name=='joint6'else R12;parts=[(rt[r['dataset'],r['key']] ,l[j,:int(il[j])])for j,r in enumerate(rr)if (r['dataset'],r['key'])in rt]
     t=torch.cat([a for a,b in parts]);s=torch.cat([b for a,b in parts]);ret=(t.exp()*(t-s)).sum(-1).mean();loss=loss+proto['old_retention_weight']*ret
    cnt=0
    if name in ('mass','identity','joint','joint6'):
     parts=[(T[r['dataset'],r['key']],l[j,:int(il[j])])for j,r in enumerate(rr)if G.get((r['dataset'],r['key']),False)];cnt=len(parts)
     if parts:
      t=torch.cat([a for a,b in parts]);s=torch.cat([b for a,b in parts]);fact=reduce_factor(t,s,torch.ones(len(t),dtype=torch.bool),'joint'if name=='joint6'else name);loss=loss+proto['clean_to_noise_factor_weight']*fact
    if not torch.isfinite(loss):raise ValueError('loss')
    opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step();losses.append(float(loss.detach()));retvals.append(float(ret.detach()));factorvals.append(float(fact.detach()));counts.append(cnt)
   print(name,'updates',len(losses),'secs',time.monotonic()-start,'loss',np.mean(losses[-32:]),flush=True)
  m.eval();model=P/(name+'-model.pt');torch.save(dict(state=m.state_dict(),mu=mu,sd=sd,vocab=vocab,arm=name),model);out={};post={}
  with torch.inference_mode():
   for s,rr in sets.items():
    vals=[]
    for r in rr:
     a=F[s,r['key']];l=m(a).log_softmax(-1);p=l.numpy();pp=collapse(p.argmax(1));v=[x[0]for x in pp];own=sequence_matches(pp,r['body_ids']);foil=sequence_matches(pp,r['foil_ids']);absent=[q for q in query if not any(tuple(r['y'][i:i+len(q)])==q for i in range(len(r['y'])-len(q)+1))];foreign=sum(len(sequence_matches(pp,list(q)))for q in absent)
     prob=partition(p,r['y'],r['alt']);lo,hi=r['body_interval'];center=200+320*np.arange(len(p));lv=[i for i,_ in collapse(p[(center>=lo-1280)&(center<hi+1280)].argmax(1))]
     vals.append(dict(key=r['key'],pair=r['pair'],role=r['role'],root=r['root'],family=r['family'],condition=r['condition'],unique=len(own)==1 and not foil,foil=len(foil),foreign=foreign,exact=v==r['y'],relative=prob['log_ref']>prob['log_foil'],ref_mass=prob['ref'],conditional=prob['conditional'],onset=r['body_ids'][0] in lv,tail=bool(sequence_matches([(x,i)for i,x in enumerate(lv)],r['body_ids'][1:])),post_sha=H(p)))
     post[s+':'+r['key']]=p
    out[s]=vals
  np.savez_compressed(P/(name+'-post.npz'),**post)
  results[name]=dict(params=sum(p.numel()for p in m.parameters()),updates=len(losses),initial_sha=sha(init)if name!='frozen12'else sha(C/'w2v_hidden12-frozen-model.pt'),model_sha=sha(model),loss_last=None if not losses else float(np.mean(losses[-32:])),ret_last=None if not retvals else float(np.mean(retvals[-32:])),factor_last=None if not factorvals else float(np.mean(factorvals[-32:])),qualified_noise_instances=sum(counts),rows=out)
  (P/'receipt.json').write_text(json.dumps(dict(gate=gate_summary,results=results),indent=2)+'\n')
  print(name,'readouts',sum(map(len,out.values())),flush=True)
if __name__=='__main__':main()
