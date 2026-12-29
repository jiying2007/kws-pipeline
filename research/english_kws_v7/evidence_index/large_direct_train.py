"""One matched direct teacher sequence-loss arm and reconstruction-only control.
All features from authorized ordinary synthetic TRAIN, no targets. Frozen Large teacher input autograd.
"""
import sys,json,hashlib,time,resource
from pathlib import Path
import numpy as np,torch,torch.nn.functional as F
from native_large import load_large
P=Path(__file__).resolve().parent;B=Path('/tmp/v1268_teacher');D=Path('/tmp/v1269_input')
sys.path[:0]=['v1134/public',str(D)]
from zipa_frontend import fbank_native
from ipa_contract import canonical_ipa,target_ipa
from input_adapter import Correction
J=lambda p:json.load(open(p));h=lambda x:hashlib.sha256(x.tobytes()).hexdigest();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
par=J(P/'parity-result.json');g=J(P/'gradient-result.json');assert par['max_abs']<.001 and par['path_winner_disagreement']==0 and par['path_max_abs']<.001 and g['C_exact_max_delta']<.001
for v in g['summary'].values():
 assert v['pearson']>.98 and v['sign_agree_above_noise']==v['above_noise'],v
R=J(B/'train-receipt.json');Z=np.load(B/'train-pcm.npz');rows=R['rows'];frozen=J(D/'train-freeze.json');train=frozen['train'];assert not set(train)&set(frozen['internal_val'])
V={x.rsplit(' ',1)[0]:int(x.rsplit(' ',1)[1])for x in Path('v1134/assets/tokens.txt').read_text().splitlines()};IPA=J('v1095/plan.json')['phone_map']['ipa'];E=V['▁'];enc=lambda q:tuple(V[c]for c in canonical_ipa(target_ipa(q,IPA),True))
look={}
for src in J('v1254_corpus/design.json')['sources']['train']:
 for a in J(Path('v1254_corpus')/src/'report.json')['rows']:look[a['sha']]=a
X={};opts={};pool={k:[i for i in train if rows[i]['kind']==k and rows[i]['support']]for k in ('wide','A','B')}
for i in train:
 r=rows[i]
 if not r['support']:continue
 a=look.get(r['clean_sha']);q=enc(r['path']);ps=[q]if a is None else [enc(x)for x in a['paths']];role=0 if a is None else a['role'];assert ps[role]==q
 opts[i]=(ps,role)
 for tag in ('clean','noise'):
  k=f'{i}|{tag}';p=Z[k];assert h(p)==r[tag+'_new_pcm_sha'];X[k]=torch.tensor(fbank_native(p)[None])
norm=np.concatenate([x[0].numpy()for x in X.values()],0);mu=torch.tensor(norm.mean(0));sd=torch.tensor(np.maximum(norm.std(0),.1));del norm
rng=np.random.default_rng(127101);schedule=[]
for s in range(192):
 lane='A'if s%2==0 else'B';w=int(rng.choice(pool['wide']));local=int(rng.choice(pool[lane]));tags=['clean'if s%4==0 else'noise','clean'if s%4==2 else'noise'];schedule.append([(w,tags[0]),(local,tags[1])])
freeze=dict(scope='Both same initialization 126512-parameter causal Correction, same 192 optimizer updates and 2 singleton samples/update, 75% paired noisy and 25% clean; true full teacher path and 3 distinct foil margin when available; no cross-time alignment; originating old 227 TRAIN group split, support qualified; train control no teacher gradient. No target or fresh board fitting.',schedule=schedule,pool={k:len(v)for k,v in pool.items()},teacher='13c3e0bb320bfe46f33910a60e241d6292fc2aa49ba78584fc8025f1f052eca5',train_receipt_sha=sha(B/'train-receipt.json'),prior_split_sha=sha(D/'train-freeze.json'),lr=.0005,ctc_weight=.15,margin_weight=.15,margin=.2,identity_weight=.015,steps=192,grad_accum=2)
(P/'train-freeze.json').write_text(json.dumps(freeze,indent=2)+'\n')
torch.set_num_threads(3);torch.set_num_interop_threads(1)
def scores(y,n,ps):
 lp=y.transpose(0,1).expand(-1,len(ps),-1);length=n.repeat(len(ps));tl=torch.tensor([len(p)for p in ps])
 def c(pre):
  paths=[(E,)+q if pre else q for q in ps];return -F.ctc_loss(lp,torch.tensor([v for q in paths for v in q]),length,tl+int(pre),reduction='none',zero_infinity=False)
 z=torch.maximum(c(False),c(True))/tl
 if not torch.isfinite(z).all():raise ValueError('infeasible path')
 return z
out={}
for arm in ('reconstruction','direct'):
 m=Correction(mu,sd);torch.manual_seed(127101);m=Correction(mu,sd);opt=torch.optim.AdamW(m.parameters(),lr=.0005,weight_decay=.0001)
 teacher=load_large(P/'large.pth') if arm=='direct'else None
 hist=[];fw=0;paths=0;t=time.monotonic()
 for step,batch in enumerate(schedule):
  opt.zero_grad();rec0=[]
  for i,tag in batch:
   x=X[f'{i}|{tag}'];cl=X[f'{i}|clean'];y=m(x);rec=F.smooth_l1_loss((y-cl)/sd,torch.zeros_like(y));identity=(y-x).abs().mean();ctc=rec*0;mar=rec*0
   if teacher is not None:
    lp,n=teacher(y,torch.tensor([y.shape[1]]));fw+=1;ps,role=opts[i];z=scores(lp,n,ps);paths+=2*len(ps);ctc=-z[role]
    neg=torch.cat((z[:role],z[role+1:]))
    if len(neg):mar=F.relu(.2-z[role]+neg).mean()
   loss=(rec+.015*identity+.15*ctc+.15*mar)/len(batch)
   if not torch.isfinite(loss):raise ValueError('nonfinite loss')
   loss.backward();rec0.append([float(v.detach())for v in (rec,identity,ctc,mar)])
  gn=torch.nn.utils.clip_grad_norm_(m.parameters(),5)
  if not torch.isfinite(gn):raise ValueError('nonfinite adapter gradient')
  opt.step();hist.append(np.mean(rec0,0).tolist())
  if (step+1)%16==0:
   print(arm,step+1,np.mean(hist[-16:],0).tolist(),'fw',fw,'rss KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
   d=P/(arm+'-progress.npz');np.savez_compressed(d,**{k:v.detach().numpy()for k,v in m.state_dict().items()})
  (P/(arm+'-history.json')).write_text(json.dumps(dict(step=step+1,metrics=hist,teacher_fw=fw,paths=paths))+'\n')
 dest=P/(arm+'.npz');np.savez_compressed(dest,**{k:v.detach().numpy()for k,v in m.state_dict().items()})
 out[arm]=dict(sha=sha(dest),params=sum(v.numel()for v in m.parameters()),updates=len(hist),presentations=len(hist)*2,teacher_forward=fw,exact_paths=paths,first=np.mean(hist[:16],0).tolist(),last=np.mean(hist[-16:],0).tolist(),seconds=time.monotonic()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 (P/'train-result.json').write_text(json.dumps(out,indent=2)+'\n');del teacher
print(out,flush=True)
