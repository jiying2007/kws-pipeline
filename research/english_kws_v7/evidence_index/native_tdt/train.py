"""Equal-budget native encoder and virtual-slot output readout, no holdout fit."""
import collections,json,hashlib,sys,time,importlib.util
from pathlib import Path
import numpy as np,torch
from torch import nn
P=Path(__file__).resolve().parent;R=P.parent;V=R/'v1322_readout';F=R/'v1326_broad_phone';C=R/'v1327_context_diversity';D=R/'v1328_band_snr'
sys.path.insert(0,str(R/'v1321_sequence'));from student import collapse,sequence_matches
_spec=importlib.util.spec_from_file_location('broad_training',F/'train.py');_mod=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_mod);alignment_detail=_mod.alignment_detail
J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
class Slots(nn.Module):
 def __init__(self,dim,n,slots):
  super().__init__();self.n=n;self.slots=slots;self.fc=nn.Linear(dim,n*slots)
  with torch.no_grad():self.fc.weight.zero_();self.fc.bias.zero_();self.fc.bias.reshape(slots,n)[:,0]=2.5
 def forward(self,x):
  a=self.fc(x);return a.reshape(*a.shape[:-2],a.shape[-2]*self.slots,self.n)
class HistoricalFusion(nn.Module):
 def __init__(self,dim,n):
  super().__init__();self.high=nn.Linear(dim,n);self.low=nn.Linear(dim,n,bias=False)
 def forward(self,x):
  n=self.high.in_features;return self.high(x[...,:n])+self.low(x[...,n:])
def pool4(x):
 return np.stack([x[i:i+4].mean(0)for i in range(0,len(x),4)]).astype(np.float32)
def standardize(data,train):
 a=np.concatenate([data[r['id']]for r in train],axis=0);mu=a.mean(0);sd=np.maximum(a.std(0),1e-5);return mu.astype(np.float32),sd.astype(np.float32)
def main():
 torch.set_num_threads(3);torch.set_num_interop_threads(1);proto=J(P/'protocol.json');M=J(P/'manifest.json');rows=M['rows'];vocab=M['vocab'];n=len(vocab);nold=26;lid={p:vocab.index(p)for p in ('HH','TH')};tr=[r for r in rows if r['train']];assert len(tr)==440
 tmeta=J(P/'tdt-feature-receipt.json');assert tmeta['manifest_sha']==sha(P/'manifest.json')and sha(P/'tdt-features.npz')==tmeta['archive_sha'];tc=np.load(P/'tdt-features.npz');tm={r['id']:r for r in tmeta['rows']}
 cache={};maps={}
 for cid,folder in [('old',V),('broad',F),('context',C),('band',D),('fresh',P)]:
  f=J(folder/'feature-receipt.json');assert sha(folder/'features.npz')==f['archive_sha'];cache[cid]=np.load(folder/'features.npz');maps[cid]={(r['split'],r['key']):r for r in f['rows']}
 def get(cid,sp,key,pcm,arm):
  z=maps[cid][sp,key];a=cache[cid][sp+':'+key+'|'+arm]
  if H(a)!=z['feature_sha'][arm] or z['pcm_sha']!=pcm or len(a)!=z['frames']:raise ValueError('feature integrity')
  return a
 wraw={};traw={}
 for r in rows:
  s=r['dataset'];key=r['key'];pcm=r['pcm_sha'];i=r['id'];t=tc[i];z=tm[i];assert z['pcm_sha']==pcm and H(t)==z['encoded_sha']and len(t)==z['encoded_frames']
  traw[i]=t
  if s=='base':hi,lo,sp,lp,ky='old','old','train','train',key
  elif s=='transfer':hi,lo,sp,lp,ky='old','old','transfer','transfer',key
  elif s=='broad':hi,lo,sp,lp,ky='broad','context','new','prior_broad',key
  elif s=='other':hi,lo,sp,lp,ky='context','context','new','new',key
  elif s in ('HH','TH'):
   if r['condition']=='clean':assert r['old_clean_exact'];hi,lo,sp,lp,ky='context','context','new','new',r['train_original_clean']
   else:hi,lo,sp,lp,ky='band','band','new','new',key
  else:hi,lo,sp,lp,ky='fresh','fresh','new','new',key
  a=get(hi,sp,ky,pcm,'w2v_hidden12');b=get(lo,lp,ky,pcm,'w2v_hidden6');assert a.shape==b.shape;wraw[i]=np.concatenate([a,b],-1)
 wm,ws=standardize(wraw,tr);tmn,ts=standardize(traw,tr);W={k:(v-wm)/ws for k,v in wraw.items()};T={k:(v-tmn)/ts for k,v in traw.items()};WP={k:pool4(v)for k,v in W.items()}
 qset=sorted({tuple(r['body_ids'])for r in rows if r['dataset'].startswith('held')})
 G={}
 for s,conds in [('base',('clean','5dB')),('broad',('clean','white')),('other',('clean','white')),('HH',('clean','white5','protected0')),('TH',('clean','white5','protected0'))]:
  g=collections.defaultdict(dict)
  for r in tr:
   if r['dataset']==s:g[r['pair']][r['role'],r['condition']]=r
  assert all(set(v)=={(i,q)for i in (0,1)for q in conds}for v in g.values())
  G[s]=[g[k]for k in sorted(g)]
 assert [len(G[k])for k in ('base','broad','other','HH','TH')]==[24,36,20,8,12]
 rng=np.random.default_rng(proto['seed']);schedule=[{s:int(rng.integers(len(g)))for s,g in G.items()}for _ in range(proto['steps'])];(P/'schedule.json').write_text(json.dumps(schedule)+'\n')
 def draw(step,sel):
  u=[]
  for s in G:
   g=G[s][sel[s]];cond='5dB'if s=='base'else 'white'if s in ('broad','other')else 'white5'if (step+(s=='TH'))%2==0 else'protected0'
   u.extend(g[i,q]for i in (0,1)for q in ('clean',cond))
  assert len(u)==20;return u
 info={};models={};topology={}
 arms={'w2v_native20':(W,1,wm,ws),'w2v_pool80_phase4':(WP,4,wm,ws),'tdt_native80':(T,1,tmn,ts),'tdt_phase2':(T,2,tmn,ts),'tdt_phase4':(T,4,tmn,ts)}
 def valid(name,r,X,slots):return len(W[r['id']])if name=='w2v_pool80_phase4'else len(X[r['id']])*slots
 for name,(X,slots,mean,sd) in arms.items():
  bad=[r['id']for r in tr if valid(name,r,X,slots)<len(r['y'])+sum(a==b for a,b in zip(r['y'],r['y'][1:]))]
  topology[name]=dict(train_total=len(tr),train_impossible=len(bad),held_impossible=sum(valid(name,r,X,slots)<len(r['y'])+sum(a==b for a,b in zip(r['y'],r['y'][1:]))for r in rows if r['dataset'].startswith('held')),transfer_impossible=sum(valid(name,r,X,slots)<len(r['y'])+sum(a==b for a,b in zip(r['y'],r['y'][1:]))for r in rows if r['dataset']=='transfer'))
  print(name,'topology',topology[name],flush=True)
  if bad:info[name]=dict(status='BLOCKED_CTC_TOPOLOGY',impossible=len(bad));continue
  m=Slots(next(iter(X.values())).shape[1],n,slots);opt=torch.optim.AdamW(m.parameters(),lr=proto['lr'],weight_decay=.01);losses=[];counts=collections.Counter();labels=collections.Counter();t0=time.monotonic()
  for step,sel in enumerate(schedule):
   rr=draw(step,sel);counts.update(r['dataset']+'|'+r['condition']for r in rr);labels.update(vocab[j]for r in rr for j in r['y'])
   xs=[torch.from_numpy(X[r['id']])for r in rr];il=torch.tensor([valid(name,r,X,slots)for r in rr]);tl=torch.tensor([len(r['y'])for r in rr]);b=torch.zeros(len(xs),max(len(x)for x in xs),xs[0].shape[1])
   for j,x in enumerate(xs):b[j,:len(x)]=x
   y=torch.tensor(sum([r['y']for r in rr],[]));l=m(b).log_softmax(-1).transpose(0,1);loss=(nn.functional.ctc_loss(l,y,il,tl,blank=0,reduction='none',zero_infinity=False)/tl).mean()
   if not torch.isfinite(loss):raise ValueError('nonfinite fit')
   opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step();losses.append(float(loss.detach()))
  m.eval();file=P/(name+'-model.pt');torch.save(dict(state=m.state_dict(),vocab=vocab,mu=mean,sd=sd,slots=slots,arm=name),file);info[name]=dict(status='TRAINED',params=sum(p.numel()for p in m.parameters()),updates=len(losses),train_instances=dict(counts),label_counts=dict(sorted(labels.items())),model_sha=sha(file),loss_last=float(np.mean(losses[-32:])),fit_seconds=time.monotonic()-t0,slots=slots)
  print(name,'trained',len(losses),info[name]['fit_seconds'],info[name]['loss_last'],flush=True);models[name]=(m,X,slots)
 for name,file,receipt in [('prior_v1327',C/'diverse_fusion-model.pt',J(C/'receipt.json')['results']['diverse_fusion']),('prior_v1328',D/'mixed-model.pt',J(D/'receipt.json')['results']['mixed'])]:
  assert sha(file)==receipt['model_sha'];c=torch.load(file,weights_only=False);assert c['vocab']==vocab;m=HistoricalFusion(768,n);m.load_state_dict(c['state']);m.eval();mean=np.r_[c['mu'],c['low_mu']];sd=np.r_[c['sd'],c['low_sd']];X={k:(v-mean)/sd for k,v in wraw.items()};models[name]=(m,X,1);info[name]=dict(status='FROZEN',params=sum(p.numel()for p in m.parameters()),updates=0,model_sha=sha(file),slots=1)
 out={}
 for name,(m,X,slots) in models.items():
  rr=[];post={}
  with torch.inference_mode():
   for r in rows:
    x=torch.from_numpy(X[r['id']]);p=m(x).log_softmax(-1).numpy()[:valid(name,r,X,slots)];pp=collapse(p.argmax(1));pred=[v[0]for v in pp];own=sequence_matches(pp,r['body_ids']);foil=sequence_matches(pp,r['foil_ids']);absent=[q for q in qset if not any(tuple(r['y'][i:i+len(q)])==q for i in range(len(r['y'])-len(q)+1))];foreign=sum(len(sequence_matches(pp,list(q)))for q in absent);ed,_,byid=alignment_detail(pred,r['y'],nold)
    rr.append(dict(id=r['id'],dataset=r['dataset'],key=r['key'],pair=r['pair'],role=r['role'],root=r['root'],family=r['family'],condition=r['condition'],unique=len(own)==1 and not foil,foil=len(foil),foreign=foreign,exact=pred==r['y'],edits=ed,ref_len=len(r['y']),frame_slots=len(p),target_ref={k:r['y'].count(j)for k,j in lid.items()},target_correct={k:byid.get(j,0)for k,j in lid.items()},target_emit={k:pred.count(j)for k,j in lid.items()},post_sha=H(p)))
    post[r['id']]=p
  np.savez_compressed(P/(name+'-post.npz'),**post);out[name]=rr;print(name,'readouts',len(rr),flush=True)
 (P/'receipt.json').write_text(json.dumps(dict(topology=topology,arms=info,rows=out),indent=2)+'\n')
if __name__=='__main__':main()
