"""Same HH/TH exposure x lexical diversity x direct lower-layer fusion."""
import collections,hashlib,json,sys,time
from pathlib import Path
import numpy as np,torch
from torch import nn
P=Path(__file__).resolve().parent;R=P.parent;V=R/'v1322_readout';C=R/'v1324_context';F=R/'v1326_broad_phone'
sys.path.insert(0,str(R/'v1325_vocab_migration'));sys.path.insert(0,str(R/'v1321_sequence'))
from vocab_migration import encode
from student import collapse,sequence_matches
import importlib.util
_spec=importlib.util.spec_from_file_location('broad_training',R/'v1326_broad_phone'/'train.py');_mod=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_mod);alignment_detail=_mod.alignment_detail
J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
# Imported previous v1326 train by module name; script current module is __main__.
class FusionHead(nn.Module):
 def __init__(self,high):
  super().__init__();self.high=high;self.low=nn.Linear(high.in_features,high.out_features,bias=False)
  with torch.no_grad():self.low.weight.zero_()
 def forward(self,x):
  n=self.high.in_features
  return self.high(x[...,:n])+self.low(x[...,n:])
def init_head(c,fuse):
    old=c['state'];n=len(c['vocab']);dim=len(c['mu']);m=nn.Linear(dim,n)
    m.load_state_dict(old)
    return FusionHead(m)if fuse else m
def main():
 torch.set_num_threads(3);torch.set_num_interop_threads(1);proto=J(P/'protocol.json');init=F/'expanded_mixed-model.pt';rec=J(F/'receipt.json')['results']['expanded_mixed'];assert sha(init)==rec['model_sha'];c=torch.load(init,weights_only=False);vocab=c['vocab'];mu,sd=c['mu'],c['sd'];nold=26
 low=C/'w2v_hidden6-frozen-model.pt';lrec=J(C/'receipt.json')['results']['w2v_hidden6-frozen'];assert sha(low)==lrec['model_sha'];lc=torch.load(low,weights_only=False);assert lc['vocab']==vocab[:nold]
 lid={p:vocab.index(p)for p in ('HH','TH')}
 cache={};maps={}
 for cid,folder in [('old',V),('ctx',C),('prior',F),('new',P)]:
  f=J(folder/'feature-receipt.json');assert sha(folder/'features.npz')==f['archive_sha'];cache[cid]=np.load(folder/'features.npz');maps[cid]={(r['split'],r['key']):r for r in f['rows']}
 sets=collections.defaultdict(list);features={};features6={}
 def get(cid,csp,r,arm):
  z=maps[cid][csp,r['key']];a=cache[cid][csp+':'+r['key']+'|'+arm]
  if H(a)!=z['feature_sha'][arm]or z['pcm_sha']!=r['pcm_sha']or len(a)!=z['frames']:raise ValueError('feature integrity')
  return a
 def add(folder,rr,s,cid,csp,lowid=None,lowsp=None):
  fam={q['family']:q for q in J(folder/'design.json')['families']}
  for rr0 in rr:
   r=dict(rr0);i=r['body_index'];r['dataset']=s;r['y']=encode(r['phones'],vocab);r['body_ids']=encode(r['parts'][i],vocab);r['foil_ids']=encode(fam[r['family']]['phones'][1-r['role']],vocab)
   a=get(cid,csp,r,'w2v_hidden12');b=get(lowid or cid,lowsp or csp,r,'w2v_hidden6');assert a.shape==b.shape
   features[s,r['key']]=torch.from_numpy((a-mu)/sd);features6[s,r['key']]=torch.from_numpy((b-lc['mu'])/lc['sd']);sets[s].append(r)
 for folder,s,cid,csp,flt in [(R/'v1320_grounded','base','old','train',None),(R/'v1321_transfer_pilot','transfer','old','transfer',None),(C,'old_held','ctx','new','held')]:
  rr=[r for r in J(folder/'board.json')['rows']if r['arm']=='original'and (flt is None or r['split']==flt)];add(folder,rr,s,cid,csp)
 add(F,[r for r in J(F/'board.json')['rows']if r['split']=='broad'],'prior_broad','prior','new','new','prior_broad')
 B=J(P/'board.json')['rows']
 for s in ('HH','TH','other','held_HH','held_TH'):add(P,[r for r in B if r['split']==s],s,'new','new')
 assert {k:len(v)for k,v in sets.items()}==dict(base=192,transfer=96,old_held=64,prior_broad=144,HH=64,TH=96,other=160,held_HH=72,held_TH=72)
 qset=sorted({tuple(r['body_ids'])for s in ('held_HH','held_TH')for r in sets[s]})
 for s in ('base','prior_broad','HH','TH','other'):
  for r in sets[s]:assert not any(tuple(r['y'][i:i+len(q)])==q for q in qset for i in range(len(r['y'])-len(q)+1))
 def groups(s,cond):
  g=collections.defaultdict(dict)
  for r in sets[s]:
   key=(r['role'],r['condition']);assert key not in g[r['pair']];g[r['pair']][key]=r
  assert all(set(v)=={(i,q)for i in (0,1)for q in ('clean',cond)}for v in g.values())
  return [g[k]for k in sorted(g)]
 G=dict(base=groups('base','5dB'),prior_broad=groups('prior_broad','white'),HH=groups('HH','white'),TH=groups('TH','white'),other=groups('other','white'))
 assert [len(G[k])for k in ('base','prior_broad','HH','TH','other')]==[48,36,16,24,40]
 def strata(gs):
  d=collections.defaultdict(list)
  for g in gs:d[g[0,'clean']['source'],g[0,'clean']['carrier']].append(g)
  return d
 def keycat(g):
  y=g[0,'clean']['body_ids']+g[1,'clean']['body_ids']
  hits={k:y.count(j)for k,j in lid.items()}
  if hits=={'HH':1,'TH':0}:return 'HH'
  if hits=={'HH':0,'TH':1}:return 'TH'
  if hits=={'HH':0,'TH':0}:return 'other'
  raise ValueError('exposure mismatch')
 old={s:strata([g for g in G['prior_broad']if keycat(g)==s])for s in ('HH','TH','other')}
 new={s:strata(G[s])for s in ('HH','TH','other')};keys=sorted(new['HH'])
 assert all(sorted(old[s])==sorted(new[s])==keys for s in new)
 for s in new:
  assert all(keycat(g)==s for gs in new[s].values()for g in gs)
 rng=np.random.default_rng(proto['seed']);schedule=[]
 for _ in range(proto['steps']):
  bi=int(rng.integers(len(G['base'])));pi=int(rng.integers(len(G['prior_broad'])));sel={}
  for s in ('HH','TH','other'):
   k=keys[int(rng.integers(len(keys)))];oi=int(rng.integers(len(old[s][k])));ni=int(rng.integers(len(new[s][k])));sel[s]=[list(k),oi,ni]
  schedule.append([bi,pi,sel])
 (P/'schedule.json').write_text(json.dumps(schedule)+'\n');results={}
 # Exact initial fusion parity on real cached PCM features (not runtime alignment).
 alone=init_head(c,False);fused=init_head(c,True)
 with torch.no_grad():
  maxerr=max(float((alone(x)-fused(torch.cat((x,features6[k]),dim=-1))).abs().max())for k,x in features.items())
 assert maxerr<2e-5
 for name in ('prior_mixed',*proto['arms']):
  fuse=name.endswith('_fusion');m=init_head(c,fuse);opt=torch.optim.AdamW(m.parameters(),lr=proto['lr'],weight_decay=.01);losses=[];counts=collections.Counter();label_counts=collections.Counter();seen=set();t0=time.monotonic()
  X=features if not fuse else {k:torch.cat((a,features6[k]),dim=-1)for k,a in features.items()}
  if name in proto['arms']:
   for bi,pi,sel in schedule:
    gg=[G['base'][bi],G['prior_broad'][pi]]
    for s in ('HH','TH','other'):
     k,oi,ni=sel[s];k=tuple(k);gg.append((new[s][k][ni]if name.startswith('diverse')else old[s][k][oi]))
    rr=[g[k]for g in gg for k in sorted(g)];assert len(rr)==20
    counts.update(r['dataset']for r in rr);seen.update((r['dataset'],r['key'])for r in rr);label_counts.update(vocab[q]for r in rr for q in r['y'])
    f=[X[r['dataset'],r['key']]for r in rr];il=torch.tensor([len(t)for t in f]);tl=torch.tensor([len(r['y'])for r in rr]);batch=torch.zeros(len(f),max(il).item(),f[0].shape[1])
    for j,x in enumerate(f):batch[j,:len(x)]=x
    y=torch.tensor(sum([r['y']for r in rr],[]));l=m(batch).log_softmax(-1).transpose(0,1);loss=(nn.functional.ctc_loss(l,y,il,tl,blank=0,reduction='none',zero_infinity=False)/tl).mean()
    if not torch.isfinite(loss):raise ValueError('nonfinite fit')
    opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step();losses.append(float(loss.detach()))
   print(name,len(losses),round(time.monotonic()-t0,1),'loss',np.mean(losses[-32:]),'HH/TH',label_counts['HH'],label_counts['TH'],flush=True)
  m.eval();model=P/(name+'-model.pt');torch.save(dict(state=m.state_dict(),vocab=vocab,mu=mu,sd=sd,low_mu=lc['mu']if fuse else None,low_sd=lc['sd']if fuse else None,name=name,fusion=fuse),model);out={};post={}
  with torch.inference_mode():
   for s,rr in sets.items():
    vals=[]
    for r in rr:
     p=m(X[s,r['key']]).log_softmax(-1).numpy();pp=collapse(p.argmax(1));pred=[q[0]for q in pp];own=sequence_matches(pp,r['body_ids']);foil=sequence_matches(pp,r['foil_ids']);absent=[q for q in qset if not any(tuple(r['y'][i:i+len(q)])==q for i in range(len(r['y'])-len(q)+1))];foreign=sum(len(sequence_matches(pp,list(q)))for q in absent);ed,ncorrect,byid=alignment_detail(pred,r['y'],nold)
     vals.append(dict(key=r['key'],pair=r['pair'],role=r['role'],root=r['root'],family=r['family'],condition=r['condition'],unique=len(own)==1 and not foil,foil=len(foil),foreign=foreign,exact=pred==r['y'],edits=ed,ref_len=len(r['y']),target_ref={k:r['y'].count(j)for k,j in lid.items()},target_correct={k:byid.get(j,0)for k,j in lid.items()},target_emit={k:pred.count(j)for k,j in lid.items()},post_sha=H(p)))
     post[s+':'+r['key']]=p
    out[s]=vals
  np.savez_compressed(P/(name+'-post.npz'),**post);results[name]=dict(params=sum(p.numel()for p in m.parameters()),input_dim=1536 if fuse else 768,updates=len(losses),train_instances=dict(counts),distinct_train_rows=len(seen),train_phone_counts=dict(sorted(label_counts.items())),initial_sha=sha(init),model_sha=sha(model),loss_last=None if not losses else float(np.mean(losses[-32:])),rows=out)
  (P/'receipt.json').write_text(json.dumps(dict(init_fusion_max_logit_error=maxerr,low_norm_model_sha=sha(low),results=results),indent=2)+'\n');print(name,'readouts',sum(map(len,out.values())),flush=True)
if __name__=='__main__':main()
