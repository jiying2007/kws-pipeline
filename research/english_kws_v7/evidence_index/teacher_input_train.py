import json,hashlib,time,sys
from pathlib import Path
import numpy as np,torch,torch.nn.functional as F
from input_adapter import Correction,Surrogate
sys.path.insert(0,'v1134/public')
from zipa_frontend import fbank_native
from ipa_contract import canonical_ipa,target_ipa
P=Path('/tmp/v1269_input');B=Path('/tmp/v1268_teacher');J=lambda p:json.load(open(p));sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();h=lambda x:hashlib.sha256(x.tobytes()).hexdigest()
R=J(B/'train-receipt.json')
Z=np.load(B/'train-pcm.npz');Y=np.load(B/'train-logp.npz');assert sha(B/'train-post.npz')==R['post_sha'] if (B/'train-post.npz').exists() else sha(B/'train-logp.npz')==R['post_sha']
U={};V={x.rsplit(' ',1)[0]:int(x.rsplit(' ',1)[1])for x in Path('v1134/assets/tokens.txt').read_text().splitlines()};IPA=J('v1095/plan.json')['phone_map']['ipa'];E=V['▁'];enc=lambda q:tuple(V[c]for c in canonical_ipa(target_ipa(q,IPA),True))
rows=R['rows'];paths=[enc(r['path'])for r in rows];rng=np.random.default_rng(126901)
for i,r in enumerate(rows):
 for t in ('clean','noise'):
  k=f'{i}|{t}';assert h(Z[k])==r[t+'_new_pcm_sha'];assert h(Y[k])==r[t+'_post_sha_new'];x=fbank_native(Z[k]);assert (len(x)-7)//2==len(Y[k]);U[k]=x
norm=np.concatenate(list(U.values()));mu=torch.tensor(norm.mean(0));sd=torch.tensor(np.maximum(norm.std(0),.1));torch.set_num_threads(2);torch.set_num_interop_threads(1)
# hold out entire ordinary groups (or wide path) from surrogate fit; enhancer also excludes them.
family=lambda r: tuple(p.rstrip('012')for p in r['path'][-3:]) if r['kind']=='wide' else (r['kind'],r['group'])
groups=sorted({str(family(r))for r in rows});held=set(groups[::5]);train=[i for i,r in enumerate(rows)if str(family(r))not in held];val=[i for i in range(len(rows))if i not in train]
schedule=[rng.choice(train,16,replace=False).tolist()for _ in range(640)];(P/'train-freeze.json').write_text(json.dumps(dict(scope='TRAIN only V1268 paired PCM/teacher post hashes; hold out entire declared local group or wide last3-phone group within TRAIN. Frozen teacher surrogate predicts raw observed teacher posterior, task loss through surrogate not full ONNX. Causal correction uses same clean/noisy physical Mel rows; exact known path CTC no cross-noise posterior alignment. No target.',train=train,internal_val=val,schedule=schedule,arms=['reconstruction','task'],surrogate_steps=384,adapter_steps=256,lr=.0007,ctc_weight=.15,baseline_graph=R['graph_sha'],receipt_sha=sha(B/'train-receipt.json')),indent=2))
def batch(ix,tags):
 keys=[f'{i}|{t}'for i,t in zip(ix,tags)];n=torch.tensor([len(U[k])for k in keys]);l=(n-7)//2;mx=int(n.max());x=torch.zeros(len(ix),mx,80);cl=x.clone();y=torch.zeros(len(ix),(mx-7)//2,127)
 for j,(k,i) in enumerate(zip(keys,ix)):
  x[j,:n[j]]=torch.tensor(U[k]);cl[j,:n[j]]=torch.tensor(U[f'{i}|clean']);y[j,:l[j]]=torch.tensor(Y[k])
 mask=torch.arange(mx)[None,:]<n[:,None];pm=torch.arange(y.shape[1])[None,:]<l[:,None]
 return x,cl,y,n,l,mask,pm
def ctc(lp,ix,l):
 pick=[j for j,i in enumerate(ix)if rows[i]['support']]
 if not pick:return lp.sum()*0
 pp=[paths[ix[j]]for j in pick];target=torch.tensor([v for p in pp for v in p]);tl=torch.tensor([len(p)for p in pp]);lead=[(E,)+p for p in pp]
 def calc(p,t,ln):return F.ctc_loss(lp[pick].transpose(0,1),t,l[pick],ln,reduction='none',zero_infinity=False)
 a=calc(pp,target,tl);b=calc(lead,torch.tensor([v for p in lead for v in p]),tl+1)
 return (torch.minimum(a,b)/tl).mean()
def save(m,name):
 w=P/(name+'.npz');np.savez_compressed(w,**{k:v.detach().numpy()for k,v in m.state_dict().items()});return sha(w)
torch.manual_seed(1269);s=Surrogate(mu,sd);opt=torch.optim.AdamW(s.parameters(),lr=.0007);history=[]
for step,ix in enumerate(schedule[:384]):
 tags=['clean'if (j+step)%2 else 'noise'for j in range(len(ix))];x,cl,y,n,l,mask,pm=batch(ix,tags);lp=s(x,n);loss=F.kl_div(lp[pm],y[pm].exp(),reduction='batchmean')
 opt.zero_grad();loss.backward();assert torch.isfinite(torch.nn.utils.clip_grad_norm_(s.parameters(),5));opt.step();history.append(float(loss.detach()))
 if (step+1)%96==0:print('surrogate',step+1,np.mean(history[-32:]),flush=True)
s.eval();s.requires_grad_(False);metrics=[]
with torch.no_grad():
 for i in val:
  for tag in ('clean','noise'):
   x,cl,y,n,l,mask,pm=batch([i],[tag]);p=s(x,n);metrics.append([float(F.kl_div(p[pm],y[pm].exp(),reduction='batchmean')),float((p[pm].argmax(-1)==y[pm].argmax(-1)).float().mean()),float(ctc(p,[i],l))])
out={'surrogate':dict(sha=save(s,'surrogate'),updates=384,presentations=384*16,params=sum(p.numel()for p in s.parameters()),initial_kl=np.mean(history[:32]),final_kl=np.mean(history[-32:]),internal_val_mean=np.mean(metrics,0).tolist(),internal_val_count=len(metrics))}
for arm in ('reconstruction','task'):
 torch.manual_seed(1270);m=Correction(mu,sd);opt=torch.optim.AdamW(m.parameters(),lr=.0007);hist=[];t0=time.monotonic()
 for step,ix in enumerate(schedule[384:]):
  tags=['clean'if (j+step)%4==0 else 'noise'for j in range(len(ix))];x,cl,y,n,l,mask,pm=batch(ix,tags);pred=m(x)
  # Fixed per-channel normalization, paired log-energy reconstruction, bounded identity correction.
  rec=F.smooth_l1_loss((pred[mask]-cl[mask])/sd,torch.zeros_like(pred[mask]));identity=(pred[mask]-x[mask]).abs().mean();closs=ctc(s(pred,n),ix,l) if arm=='task' else rec*0
  loss=rec+.015*identity+.15*closs;assert torch.isfinite(loss);opt.zero_grad();loss.backward();assert torch.isfinite(torch.nn.utils.clip_grad_norm_(m.parameters(),5));opt.step();hist.append([float(rec.detach()),float(identity.detach()),float(closs.detach())])
  if (step+1)%64==0:print(arm,step+1,np.mean(hist[-32:],0),flush=True)
 m.eval();err=[]
 with torch.no_grad():
  for i in val:
   for tag in ('clean','noise'):
    x,cl,y,n,l,mask,pm=batch([i],[tag]);p=m(x);err.append([float((x-cl).abs().mean()),float((p-cl).abs().mean()),float((p-x).abs().mean()),float(ctc(s(p,n),[i],l))])
 out[arm]=dict(sha=save(m,arm),updates=256,presentations=256*16,params=sum(p.numel()for p in m.parameters()),first=np.mean(hist[:32],0).tolist(),last=np.mean(hist[-32:],0).tolist(),internal_val_mean=np.mean(err,0).tolist(),seconds=time.monotonic()-t0)
 (P/'train-result.json').write_text(json.dumps(out,indent=2)+'\n')
print(out,flush=True)
