"""Matched noisy feature repair, same fixed TRAIN only, actual native fused features and CTC head."""
import sys,json,hashlib,time,collections,resource
from pathlib import Path
import numpy as np,torch,torch.nn.functional as F
P=Path(__file__).resolve().parent;R=P.parent/'restore';V2=P.parent/'v1272';OLD=R/'KWS-V1271-Large-Direct-Gradient'
B=R/'KWS-V1268-Teacher-Adaptation-Noise-Location';D=R/'KWS-V1269-Teacher-Input-Adaptation/v1269_input';Q=R/'KWS-V1254-Qualified-Context-Corpus-Teacher/v1254_corpus';W=R/'KWS-V1095-V1101-General-Phoneme-Pretraining-Private-20261227.zip/v1095'
sys.path[:0]=[str(V2),str(R/'KWS-V1134-V1142-ZIPA-Private-Evidence-20261228.zip/v1134/public')]
from native_large import load_large
from zipa_frontend import fbank_native
from ipa_contract import canonical_ipa,target_ipa
from route_adapter import RouteAdapter
J=lambda p:json.load(open(p));h=lambda x:hashlib.sha256(x.tobytes()).hexdigest();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,x): (P/name).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
torch.set_num_threads(3);torch.set_num_interop_threads(1)
V={x.rsplit(' ',1)[0]:int(x.rsplit(' ',1)[1])for x in (OLD/'tokens.txt').read_text().splitlines()};IPA=J(W/'plan.json')['phone_map']['ipa'];E=V['▁'];enc=lambda q:tuple(V[c]for c in canonical_ipa(target_ipa(q,IPA),True))
def scores(y,n,ps):
 lp=y.transpose(0,1).expand(-1,len(ps),-1);length=n.repeat(len(ps));tl=torch.tensor([len(p)for p in ps])
 def c(pre):
  a=[(E,)+q if pre else q for q in ps]
  return -F.ctc_loss(lp,torch.tensor([v for q in a for v in q]),length,tl+int(pre),reduction='none',zero_infinity=False)
 return torch.maximum(c(False),c(True))/tl
R0=J(B/'train-receipt.json')['rows'];Z=np.load(B/'train-pcm.npz');split=J(D/'train-freeze.json');assert not set(split['train'])&set(split['internal_val'])
look={}
for root in J(Q/'design.json')['sources']['train']:
 for a in J(Q/root/'report.json')['rows']:look[a['sha']]=a
pool={k:[i for i in split['train'] if R0[i]['support'] and R0[i]['kind']==k and (k=='wide' or R0[i]['clean_sha'] in look)]for k in ('wide','A','B')}
rng=np.random.default_rng(127304)
layout={i:(0 if j%2==0 else 160) for k,l in pool.items() for j,i in enumerate(sorted(l))}
schedule=[]
for s in range(256):
    batch=[]
    for lane in ('wide','A','B','B'):
        i=int(rng.choice(pool[lane]));batch.append((i,'clean' if (s+len(batch))%4==0 else 'noise'))
    schedule.append(batch)
freeze=dict(base='6fe202ccd0304686694939ea8a8c5e41e7fa0a7c',teacher=sha(V2/'large.pth'),source_probe_sha=sha(P/'receipt.json'),train_receipt_sha=sha(B/'train-receipt.json'),split_sha=sha(D/'train-freeze.json'),pool={k:len(v)for k,v in pool.items()},layout=layout,schedule=schedule,steps=256,slots_per_step=4,lr=.0006,margin=.2,ctc_weight=.15,margin_weight=.15,identity_weight=.02,scope='Exact old TRAIN only; physical clean/noise within same renderer bounds, 0/+160 offset alternated within lane. Wide full. All train support qualified. Two matched parameter arms direct512 alone vs cross-band conditioned; zero-init and unchanged 512 bypass. Same schedule, no held selection. True native frozen CTC head differentiable; frozen encoder cache. No target. Teacher research only.')
save('route-freeze.json',freeze)
G=load_large(V2/'large.pth');cap={};handle=G.encoder.downsample_output.register_forward_pre_hook(lambda mod,args:cap.update(fused=args[0].detach().clone()))
def head(x):return G.ctc_output(G.encoder.downsample_output(x).permute(1,0,2))
X={};opts={};rows=[];fw=0;parity=0.;t=time.monotonic()
with torch.no_grad():
 for i in sorted(layout):
  off=layout[i];r=R0[i];a=look.get(r['clean_sha']);q=enc(r['path']);ps=[q]if a is None else [enc(x)for x in a['paths']];role=0 if a is None else a['role'];assert ps[role]==q;opts[i]=(ps,role)
  rr=dict(i=i,kind=r['kind'],off=off,role=role)
  for tag in ('clean','noise'):
   pcm=Z[f'{i}|{tag}'];assert h(pcm)==r[tag+'_new_pcm_sha']
   if a is not None:
    assert len(pcm)==a['samples'];pcm=pcm[a['render_start']:min(len(pcm),a['render_end']+16*off)]
   f=torch.tensor(fbank_native(pcm)[None]);y,n=G(f,torch.tensor([f.shape[1]]));fw+=1;x=cap['fused'];assert len(x)==int(n[0]);parity=max(parity,float((head(x)-y).abs().max()));assert parity==0.;X[i,tag]=x
   rr[tag+'_pcm_sha']=h(pcm);rr[tag+'_hidden_sha']=h(x.numpy())
  assert X[i,'noise'].shape==X[i,'clean'].shape
  rows.append(rr)
  if len(rows)%32==0:print('capture',len(rows),fw,flush=True)
handle.remove()
save('route-cache-receipt.json',dict(rows=rows,forwards=fw,head_noop_parity=parity,seconds=time.monotonic()-t))
np.savez_compressed(P/'route-train-hidden.npz',**{f'{i}|{tag}':x.numpy()for (i,tag),x in X.items()})
norm=torch.cat([x.reshape(-1,1024)for x in X.values()],0);mean=norm.mean(0);sd=norm.std(0,unbiased=False).clamp_min(.05);del norm
out={}
for arm,cross in [('direct',False),('cross',True)]:
 torch.manual_seed(127304);m=RouteAdapter(mean,sd,cross);params=list(m.parameters());opt=torch.optim.AdamW(params,lr=.0006,weight_decay=.0001)
 test=X[schedule[0][0][0],schedule[0][0][1]];assert torch.equal(m(test),test)
 hist=[];paths=0;hf=0;t=time.monotonic()
 for s,batch in enumerate(schedule):
  opt.zero_grad();vv=[]
  for i,tag in batch:
   x=X[i,tag];ref=X[i,'clean'];y=m(x);assert torch.equal(y[...,512:],x[...,512:]);n=torch.tensor([len(y)]);ps,role=opts[i]
   lp=head(y);hf+=1;sc=scores(lp,n,ps);paths+=2*len(ps)
   if not torch.isfinite(sc).all():raise ValueError('infeasible train path')
   oth=torch.cat((sc[:role],sc[role+1:]));mar=F.relu(.2-sc[role]+oth).mean() if len(oth) else sc[role]*0
   rec=F.smooth_l1_loss((y[...,:512]-ref[...,:512])/sd[:512],torch.zeros_like(y[...,:512]));ident=((y[...,:512]-x[...,:512])/sd[:512]).abs().mean()
   loss=(rec+.15*(-sc[role])+.15*mar+.02*ident)/len(batch);loss.backward();vv.append([float(v.detach())for v in (rec,-sc[role],mar,ident)])
  gn=torch.nn.utils.clip_grad_norm_(params,3);assert torch.isfinite(gn);opt.step();hist.append(np.mean(vv,0).tolist())
  if (s+1)%32==0:print(arm,s+1,np.mean(hist[-32:],0),flush=True)
 f=P/('route-'+arm+'.npz');np.savez_compressed(f,**{k:v.detach().numpy()for k,v in m.state_dict().items()});out[arm]=dict(sha=sha(f),params=sum(p.numel()for p in params),updates=len(hist),presentations=len(hist)*4,head_forward=hf,paths=paths,first=np.mean(hist[:32],0).tolist(),last=np.mean(hist[-32:],0).tolist(),seconds=time.monotonic()-t);save('route-'+arm+'-history.json',dict(history=hist))
save('route-train-result.json',dict(arms=out,encoder_forward=fw,head_parity_forward=fw,cache_sha=sha(P/'route-train-hidden.npz'),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
print('done',out,flush=True)
