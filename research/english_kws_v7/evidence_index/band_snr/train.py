"""Equal-budget white/protected/mixed synthetic training on fixed dual-layer readout."""
import collections,hashlib,json,sys,time,importlib.util
from pathlib import Path
import numpy as np,torch
from torch import nn
P=Path(__file__).resolve().parent;R=P.parent;V=R/'v1322_readout';C=R/'v1324_context';F=R/'v1326_broad_phone';D=R/'v1327_context_diversity'
sys.path.insert(0,str(R/'v1325_vocab_migration'));sys.path.insert(0,str(R/'v1321_sequence'))
from vocab_migration import encode
from student import collapse,sequence_matches
_spec=importlib.util.spec_from_file_location('broad_training',F/'train.py');_mod=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_mod);alignment_detail=_mod.alignment_detail
J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
class FusionHead(nn.Module):
 def __init__(self,dim,n):
  super().__init__();self.high=nn.Linear(dim,n);self.low=nn.Linear(dim,n,bias=False)
 def forward(self,x):
  n=self.high.in_features
  return self.high(x[...,:n])+self.low(x[...,n:])
def main():
 torch.set_num_threads(3);torch.set_num_interop_threads(1);proto=J(P/'protocol.json');oldrec=J(D/'receipt.json')['results']
 init=D/'diverse_fusion-model.pt';assert sha(init)==oldrec['diverse_fusion']['model_sha'];c=torch.load(init,weights_only=False);vocab=c['vocab'];mu,sd=c['mu'],c['sd'];lo_mu,lo_sd=c['low_mu'],c['low_sd'];nold=26
 lid={p:vocab.index(p)for p in ('HH','TH')};cache={};maps={}
 for cid,folder in [('old',V),('context',C),('broad',F),('prior',D),('fresh',P)]:
  f=J(folder/'feature-receipt.json');assert sha(folder/'features.npz')==f['archive_sha'];cache[cid]=np.load(folder/'features.npz');maps[cid]={(r['split'],r['key']):r for r in f['rows']}
 sets=collections.defaultdict(list);X={}
 def get(cid,sp,key,pcm,arm):
  z=maps[cid][sp,key];a=cache[cid][sp+':'+key+'|'+arm]
  if H(a)!=z['feature_sha'][arm] or z['pcm_sha']!=pcm or len(a)!=z['frames']:raise ValueError('feature integrity')
  return a
 def add(folder,rr,s,cid,sp,lowid=None,lowsp=None,clean_old=False):
  fam={q['family']:q for q in J(folder/'design.json')['families']}
  for rr0 in rr:
   r=dict(rr0);i=r['body_index'];r['dataset']=s;r['y']=encode(r['phones'],vocab);r['body_ids']=encode(r['parts'][i],vocab);r['foil_ids']=encode(fam[r['family']]['phones'][1-r['role']],vocab)
   key=r['key'];pcm=r['pcm_sha']
   if clean_old:
    assert r['condition']=='clean'and r['old_clean_exact'];key=r['train_original_clean']
   a=get(cid,sp,key,pcm,'w2v_hidden12');b=get(lowid or cid,lowsp or sp,key,pcm,'w2v_hidden6');assert a.shape==b.shape
   X[s,r['key']]=torch.from_numpy(np.concatenate([(a-mu)/sd,(b-lo_mu)/lo_sd],axis=-1));sets[s].append(r)
 for folder,s,cid,sp,flt in [(R/'v1320_grounded','base','old','train',None),(R/'v1321_transfer_pilot','transfer','old','transfer',None),(C,'old_held','context','new','held'),(D,'other','prior','new','other')]:
  rr=[r for r in J(folder/'board.json')['rows']if r['arm']=='original'and(flt is None or r['split']==flt)];add(folder,rr,s,cid,sp)
 add(F,[r for r in J(F/'board.json')['rows']if r['split']=='broad'],'prior_broad','broad','new','prior','prior_broad')
 add(D,[r for r in J(D/'board.json')['rows']if r['split'].startswith('held_')],'prior_held','prior','new')
 B=J(P/'board.json')['rows']
 for s in ('HH','TH'):
  add(D,[r for r in B if r['split']==s and r['condition']=='clean'],s,'prior','new',clean_old=True)
  add(D,[r for r in B if r['split']==s and r['condition']!='clean'],s,'fresh','new')
 for s in ('held_HH','held_TH'):add(P,[r for r in B if r['split']==s],s,'fresh','new')
 assert {k:len(v)for k,v in sets.items()}==dict(base=192,transfer=96,old_held=64,other=160,prior_broad=144,prior_held=144,HH=96,TH=144,held_HH=80,held_TH=80)
 qset=sorted({tuple(r['body_ids'])for s in ('held_HH','held_TH')for r in sets[s]})
 for s in ('base','prior_broad','other','HH','TH'):
  for r in sets[s]:assert not any(tuple(r['y'][i:i+len(q)])==q for q in qset for i in range(len(r['y'])-len(q)+1))
 def groups(s,conds):
  g=collections.defaultdict(dict)
  for r in sets[s]:
   k=(r['role'],r['condition']);assert k not in g[r['pair']];g[r['pair']][k]=r
  assert all(set(v)=={(i,q)for i in (0,1)for q in conds}for v in g.values())
  return [g[k]for k in sorted(g)]
 G=dict(base=groups('base',('clean','5dB')),prior_broad=groups('prior_broad',('clean','white')),other=groups('other',('clean','white')),HH=groups('HH',('clean','white5','protected0')),TH=groups('TH',('clean','white5','protected0')))
 assert [len(G[k])for k in ('base','prior_broad','other','HH','TH')]==[48,36,40,16,24]
 rng=np.random.default_rng(proto['seed']);schedule=[{s:int(rng.integers(len(g)))for s,g in G.items()}for _ in range(proto['steps'])]
 (P/'schedule.json').write_text(json.dumps(schedule)+'\n');results={}
 for name in ('prior_repeat_fusion','prior_diverse_fusion',*proto['arms']):
  m=FusionHead(len(mu),len(vocab));initial=init
  if name=='prior_repeat_fusion':initial=D/'repeat_fusion-model.pt';assert sha(initial)==oldrec['repeat_fusion']['model_sha']
  ini=torch.load(initial,weights_only=False)
  assert all(np.array_equal(ini[k],c[k])for k in ('mu','sd','low_mu','low_sd'))and ini['vocab']==vocab
  m.load_state_dict(ini['state']);opt=torch.optim.AdamW(m.parameters(),lr=proto['lr'],weight_decay=.01);losses=[];counts=collections.Counter();labels=collections.Counter();seen=set();t0=time.monotonic()
  if name in proto['arms']:
   for step,sel in enumerate(schedule):
    rr=[]
    for s in ('base','prior_broad','other','HH','TH'):
     g=G[s][sel[s]]
     if s in ('HH','TH'):
      cond='white5'if name=='white'else'protected0'if name=='protected'else'white5'if (step+(s=='TH'))%2==0 else'protected0'
     else:cond='5dB'if s=='base'else'white'
     rr.extend(g[i,q]for i in (0,1)for q in ('clean',cond))
    assert len(rr)==20
    counts.update((r['dataset']+'|'+r['condition'])for r in rr);seen.update((r['dataset'],r['key'])for r in rr);labels.update(vocab[q]for r in rr for q in r['y'])
    f=[X[r['dataset'],r['key']]for r in rr];il=torch.tensor([len(t)for t in f]);tl=torch.tensor([len(r['y'])for r in rr]);batch=torch.zeros(len(f),max(il).item(),f[0].shape[1])
    for j,x in enumerate(f):batch[j,:len(x)]=x
    y=torch.tensor(sum([r['y']for r in rr],[]));l=m(batch).log_softmax(-1).transpose(0,1);loss=(nn.functional.ctc_loss(l,y,il,tl,blank=0,reduction='none',zero_infinity=False)/tl).mean()
    if not torch.isfinite(loss):raise ValueError('nonfinite fit')
    opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step();losses.append(float(loss.detach()))
   print(name,len(losses),round(time.monotonic()-t0,1),'loss',np.mean(losses[-32:]),'HH/TH',labels['HH'],labels['TH'],flush=True)
  m.eval();model=P/(name+'-model.pt');torch.save(dict(state=m.state_dict(),vocab=vocab,mu=mu,sd=sd,low_mu=lo_mu,low_sd=lo_sd,name=name,fusion=True),model);out={};post={}
  with torch.inference_mode():
   for s,rr in sets.items():
    vals=[]
    for r in rr:
     p=m(X[s,r['key']]).log_softmax(-1).numpy();pp=collapse(p.argmax(1));pred=[q[0]for q in pp];own=sequence_matches(pp,r['body_ids']);foil=sequence_matches(pp,r['foil_ids']);absent=[q for q in qset if not any(tuple(r['y'][i:i+len(q)])==q for i in range(len(r['y'])-len(q)+1))];foreign=sum(len(sequence_matches(pp,list(q)))for q in absent);ed,ncorrect,byid=alignment_detail(pred,r['y'],nold)
     vals.append(dict(key=r['key'],pair=r['pair'],role=r['role'],root=r['root'],family=r['family'],condition=r['condition'],unique=len(own)==1 and not foil,foil=len(foil),foreign=foreign,exact=pred==r['y'],edits=ed,ref_len=len(r['y']),target_ref={k:r['y'].count(j)for k,j in lid.items()},target_correct={k:byid.get(j,0)for k,j in lid.items()},target_emit={k:pred.count(j)for k,j in lid.items()},post_sha=H(p)))
     post[s+':'+r['key']]=p
    out[s]=vals
  np.savez_compressed(P/(name+'-post.npz'),**post);results[name]=dict(params=sum(p.numel()for p in m.parameters()),updates=len(losses),train_instances=dict(counts),distinct_train_rows=len(seen),train_phone_counts=dict(sorted(labels.items())),initial_sha=sha(initial),model_sha=sha(model),loss_last=None if not losses else float(np.mean(losses[-32:])),rows=out)
  (P/'receipt.json').write_text(json.dumps(dict(results=results),indent=2)+'\n');print(name,'readouts',sum(map(len,out.values())),flush=True)
if __name__=='__main__':main()
