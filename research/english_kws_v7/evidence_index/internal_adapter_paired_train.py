import os,sys,json,hashlib,time,collections,resource
from pathlib import Path
import numpy as np,torch,torch.nn.functional as F
from native_large import load_large
from internal_adapter import InternalAdapters
P=Path(__file__).resolve().parent;R=P.parent/'restore'
B=R/'KWS-V1268-Teacher-Adaptation-Noise-Location';D=R/'KWS-V1269-Teacher-Input-Adaptation/v1269_input';OLD=R/'KWS-V1271-Large-Direct-Gradient'
Q=R/'KWS-V1254-Qualified-Context-Corpus-Teacher/v1254_corpus';W=R/'KWS-V1095-V1101-General-Phoneme-Pretraining-Private-20261227.zip/v1095'
sys.path[:0]=[str(R/'KWS-V1134-V1142-ZIPA-Private-Evidence-20261228.zip/v1134/public'),str(R/'KWS-V1244-Wide-CTC-Length-Calibration/v1244_wide')]
from zipa_frontend import fbank_native
from ipa_contract import canonical_ipa,target_ipa
from length_contract import contrastive,strict_cutoff
J=lambda p:json.load(open(p)); h=lambda x:hashlib.sha256(x.tobytes()).hexdigest();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,x): (P/name).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
torch.set_num_threads(3);torch.set_num_interop_threads(1)
V={x.rsplit(' ',1)[0]:int(x.rsplit(' ',1)[1])for x in (OLD/'tokens.txt').read_text().splitlines()};IPA=J(W/'plan.json')['phone_map']['ipa'];E=V['▁'];enc=lambda q:tuple(V[c]for c in canonical_ipa(target_ipa(q,IPA),True))
def scores(y,n,ps):
 lp=y.transpose(0,1).expand(-1,len(ps),-1);length=n.repeat(len(ps));tl=torch.tensor([len(p)for p in ps])
 def c(pre):
  a=[(E,)+q if pre else q for q in ps]
  return -F.ctc_loss(lp,torch.tensor([v for q in a for v in q]),length,tl+int(pre),reduction='none',zero_infinity=False)
 return torch.maximum(c(False),c(True))/tl
assert sha(P/'large.pth')=='13c3e0bb320bfe46f33910a60e241d6292fc2aa49ba78584fc8025f1f052eca5'
G=load_large(P/'large.pth'); names=[f'encoder.encoders.{s}.encoder.layers.{l}.feed_forward{m}.in_proj' for s in (4,5) for l in (2,3) for m in (1,2,3)]
def forward(x): return G(x,torch.tensor([x.shape[1]]))
# reverify unchanged native exact input on restored reference; no new training before this check
ZZ=np.load(OLD/'reference-features.npz');YY=np.load(OLD/'reference-post.npz');ref=[]
for k in ZZ.files:
 with torch.no_grad():z,n=forward(torch.tensor(ZZ[k][None] if ZZ[k].ndim==2 else ZZ[k]));y=z.numpy().reshape(-1,127);truth=YY[k].reshape(-1,127)
 ref.append(float(np.max(np.abs(y-truth))))
assert max(ref)<.001,ref
save('paired-parity.json',dict(rows=len(ref),max_abs=max(ref)))
print('parity',max(ref),flush=True)
r=J(B/'train-receipt.json')['rows'];Z=np.load(B/'train-pcm.npz');split=J(D/'train-freeze.json');assert not set(split['train'])&set(split['internal_val'])
look={}
for src in J(Q/'design.json')['sources']['train']:
 for a in J(Q/src/'report.json')['rows']:look[a['sha']]=a
pool={k:[i for i in split['train'] if r[i]['support'] and r[i]['kind']==k and (k=='wide' or r[i]['clean_sha'] in look)]for k in ('wide','A','B')}
rng=np.random.default_rng(127202);schedule=[]
for j in range(64):
 lane=('wide','A','B','B')[j%4];i=int(rng.choice(pool[lane]));schedule.append([i,0 if j%2==0 else 160])
freeze=dict(base='20890036ac45f75f2dcf4fee39a560d988bdb20e',teacher_sha=sha(P/'large.pth'),train_sha=sha(B/'train-receipt.json'),split_sha=sha(D/'train-freeze.json'),schedule=schedule,qualified_pool={k:len(v)for k,v in pool.items()},names=names,rank=8,steps=64,lr=.0004,margin=.2,anchor_weights=[0,1],scope='Frozen prior ordinary TRAIN only. Same clean/noisy physical crop per example; local renderer bounds 0/+160 ms, wide full. Prior FROZEN ordinary evaluation is historical, not fresh target acceptance.')
assert freeze['schedule']==J(P/'freeze.json')['schedule']
freeze['scope']+=' Paired arm separately preregistered: teacher clean confidence qualified by exact local role winner; noisy frame consistency on same physical grid, clean retention always. No held-result-based tuning.'
freeze['anchor_weights']=[1,1];save('paired-freeze.json',freeze)
X={};opts={};anchor={};anchor_ok={};counts=collections.Counter()
for i,off in schedule:
 if (i,off) in opts:continue
 a=look.get(r[i]['clean_sha']);q=enc(r[i]['path']);ps=[q]if a is None else [enc(x)for x in a['paths']];role=0 if a is None else a['role'];assert ps[role]==q
 opts[i,off]=(ps,role)
 for tag in ('clean','noise'):
  pcm=Z[f'{i}|{tag}'];assert h(pcm)==r[i][tag+'_new_pcm_sha']
  if a is not None:
   assert len(pcm)==a['samples'];pcm=pcm[a['render_start']:min(len(pcm),a['render_end']+16*off)]
  x=torch.tensor(fbank_native(pcm)[None]);X[i,off,tag]=x
 with torch.no_grad():
  y,n=forward(X[i,off,'clean']);anchor[i,off]=y.detach();counts['anchor_forward']+=1
  v=scores(y,n,ps);anchor_ok[i,off]=bool(len(ps)==1 or (torch.isfinite(v[role]) and v[role]>max(v[j]for j in range(len(ps))if j!=role)));counts['anchor_paths']+=2*len(ps)
print('prepared',len(opts),'confidence',sum(anchor_ok.values()),flush=True);save('paired-qualified.json',dict(n=len(opts),eligible=sum(anchor_ok.values())))
for arm,aw in [('paired',1.)]:
 torch.manual_seed(127202);A=InternalAdapters(G,names);params=list(A.parameters());opt=torch.optim.AdamW(params,lr=.0004,weight_decay=.0001)
 # exact zero-init check on one clean and noise, all original parameters frozen
 assert all(not p.requires_grad for p in G.parameters())
 with torch.no_grad():
  x=X[*schedule[0],'clean'];y=forward(x)[0];A.active=False;y0=forward(x)[0];A.active=True;assert torch.equal(y,y0);counts['zero_forwards']+=2
 hist=[];t=time.monotonic()
 for step,(i,off) in enumerate(schedule):
  opt.zero_grad();ps,role=opts[i,off];vals=[]
  for tag in ('noise','clean'):
   y,n=forward(X[i,off,tag]);counts[arm+'_train_forward']+=1
   z=scores(y,n,ps);counts[arm+'_paths']+=2*len(ps)
   if not torch.isfinite(z).all():raise ValueError('infeasible CTC path')
   other=torch.cat([z[:role],z[role+1:]]);mar=F.relu(.2-z[role]+other).mean() if len(other) else z[role]*0
   kl=F.kl_div(y,anchor[i,off],log_target=True,reduction='none').sum(-1).mean() if tag=='clean' or anchor_ok[i,off] else z[role]*0
   loss=(-z[role]+.5*mar+aw*kl)/2;loss.backward();vals.append([float(v.detach())for v in (-z[role],mar,kl)])
  gn=torch.nn.utils.clip_grad_norm_(params,2);assert torch.isfinite(gn);opt.step();hist.append(np.mean(vals,0).tolist())
  if (step+1)%8==0:
   np.savez_compressed(P/(arm+'-progress.npz'),**{k:v.detach().numpy()for k,v in A.state_dict().items()})
   save(arm+'-progress.json',dict(step=step+1,history=hist,counts=counts))
   print(arm,step+1,np.mean(hist[-8:],0),flush=True)
 f=P/(arm+'.npz');np.savez_compressed(f,**{k:v.detach().numpy()for k,v in A.state_dict().items()})
 save(arm+'.json',dict(sha=sha(f),params=sum(p.numel()for p in params),updates=64,presentations=128,first=np.mean(hist[:8],0).tolist(),last=np.mean(hist[-8:],0).tolist(),seconds=time.monotonic()-t,counts=counts))
 A.close()
save('paired-train-counts.json',dict(counts=counts,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
print('trained',counts,flush=True)
