"""True final-stack matched control vs joint fixed-floor event risk; no hold example used."""
import sys,json,hashlib,time,collections,resource,itertools
from pathlib import Path
import numpy as np,torch,torch.nn.functional as F
P=Path(__file__).resolve().parent;R=P.parent/'restore';V2=P.parent/'v1272';V3=P.parent/'v1273_fusion';OLD=R/'KWS-V1271-Large-Direct-Gradient';B=R/'KWS-V1268-Teacher-Adaptation-Noise-Location'
sys.path[:0]=[str(V2),str(R/'KWS-V1134-V1142-ZIPA-Private-Evidence-20261228.zip/v1134/public')]
from native_large import load_large
from internal_adapter import InternalAdapters
from ipa_contract import canonical_ipa,target_ipa
from event_risk import event_loss,event_evidence
J=lambda p:json.load(open(p));h=lambda x:hashlib.sha256(x.tobytes()).hexdigest();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,x):(P/name).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
torch.set_num_threads(3);torch.set_num_interop_threads(1)
V={x.rsplit(' ',1)[0]:int(x.rsplit(' ',1)[1])for x in (OLD/'tokens.txt').read_text().splitlines()};IPA=J(R/'KWS-V1095-V1101-General-Phoneme-Pretraining-Private-20261227.zip/v1095/plan.json')['phone_map']['ipa'];E=V['▁'];enc=lambda q:tuple(V[c]for c in canonical_ipa(target_ipa(q,IPA),True))
def minframes(q):return len(q)+sum(a==b for a,b in zip(q,q[1:]))
def scores(y,n,ps):
 lp=y.transpose(0,1).expand(-1,len(ps),-1);length=n.repeat(len(ps));tl=torch.tensor([len(p)for p in ps])
 def c(pre):
  a=[(E,)+q if pre else q for q in ps]
  return -F.ctc_loss(lp,torch.tensor([v for q in a for v in q]),length,tl+int(pre),reduction='none',zero_infinity=False)
 return torch.maximum(c(False),c(True))/tl
F0=J(P/'capture-freeze.json');T=J(P/'capture-receipt.json');assert sha(P/'event-train-cache.npz')==T['cache_sha'];Z=np.load(P/'event-train-cache.npz')
old=J(OLD/'native/calibration.json');WZ=np.load(V3/'stack-train-entry.npz');WF=np.load(V3/'route-train-hidden.npz');assert sha(V3/'stack-train-entry.npz')==J(V3/'stack-train-result.json')['cache_sha'] and sha(V3/'route-train-hidden.npz')==J(V3/'route-train-result.json')['cache_sha']
rr=J(B/'train-receipt.json')['rows'];groups=F0['groups']
Q=R/'KWS-V1254-Qualified-Context-Corpus-Teacher/v1254_corpus';families={}
for src in J(Q/'design.json')['sources']['train']:
 for row in J(Q/src/'report.json')['rows']:
  k=(src,row['group']);v=row['family'];assert k not in families or families[k]==v;families[k]=v
fam=[families[a['source'],a['group']]for a in groups]
qps=[[enc(q)for q in a['paths']]for a in groups];assert all(len(set(q))==4 for q in qps)
wide=F0['wide_ids'];wp={i:enc(rr[i]['path'])for i in wide};WL={i:len(WZ[f'{i}|clean'])for i in wide}
X={};FUSED={};receipt={f"{r['i']}|{r['offset']}|{r['tag']}":r for r in T['rows']}
PZ=np.load(P/'event-train-pcm.npz');assert sha(P/'event-train-pcm.npz')==T['pcm_sha'];snrs=collections.defaultdict(list);pc=0
for a in groups:
 for i in a['ids']:
  c=PZ[f'{i}|0|clean'].astype(float)
  for tag in ('clean','noise1','noise2'):
   k0=f'{i}|0|{tag}';k1=f'{i}|160|{tag}';u=PZ[k0];v=PZ[k1];assert h(u)==receipt[k0]['pcm_sha']and h(v)==receipt[k1]['pcm_sha']and len(v)-len(u)==2560 and np.array_equal(u,v[:len(u)]);pc+=1
   if tag!='clean':
    delta=u.astype(float)-c;db=20*np.log10(np.linalg.norm(c)/max(np.linalg.norm(delta),1e-20));assert abs(db-(10 if tag=='noise1'else 15))<.08;snrs[tag].append(float(db))
save('train-pcm-audit.json',dict(prefix_pairs=pc,snr={k:dict(n=len(v),min=min(v),max=max(v))for k,v in snrs.items()}))

for a in groups:
 for i in a['ids']:
  for off in (0,160):
   for tag in ('clean','noise1','noise2'):
    key=f'{i}|{off}|{tag}';x=Z[key+'|entry'];z=Z[key+'|fused'];r=receipt[key];assert h(x)==r['entry_sha'] and h(z)==r['fused_sha'] and len(x)==len(z)
    X[key]=torch.tensor(x);FUSED[key]=torch.tensor(z)
for j,a in enumerate(groups):
 need=max(minframes((E,)+q)for q in qps[j])
 assert all(len(X[f'{i}|{off}|{tag}'])>=need for i in a['ids']for off in (0,160)for tag in ('clean','noise1','noise2'))
eligible={};others={}
for j,ps in enumerate(qps):
 eligible[j]=[i for i in wide if wp[i] not in ps and WL[i]>=max(minframes((E,)+q)for q in [wp[i],*ps])]
 assert eligible[j]
 # Cross-family complete query negatives: same lane, no shared exact role path,
 # and every physical local cut can represent every foil of the other query.
 others[j]=[]
 for k,qs in enumerate(qps):
  if k==j or fam[k]==fam[j] or groups[k]['lane']!=groups[j]['lane'] or set(ps)&set(qs):continue
  need=max(minframes((E,)+q)for q in qs)
  if not all(len(X[f'{i}|{off}|{tag}'])>=need for i in groups[j]['ids']for off in (0,160)for tag in ('clean','noise1','noise2')):continue
  w=[i for i in eligible[j] if i in wide and wp[i] not in qs and WL[i]>=max(minframes((E,)+q)for q in qs)]
  if w:others[j].append((k,w))
 assert others[j]
rng=np.random.default_rng(1276);schedule=[];pool={(lane,root):[j for j,a in enumerate(groups)if a['lane']==lane and a['root']==root]for lane in ('A','B')for root in ('piper','little')}
grid=list(itertools.product(('A','B'),('piper','little'),(0,160),('clean','noise1','noise2')))
for rep in range(8):
 for lane,root,off,tag in rng.permutation(np.array(grid,object)):
  j=int(rng.choice(pool[lane,root]));k,w=others[j][int(rng.integers(len(others[j])))];i=int(rng.choice(w));schedule.append([j,int(off),tag,i,k])
names=J(V3/'stack-freeze.json')['names']
save('train-freeze.json',dict(scope='Matched 192 updates x 5 actual native stack presentations; 24 complete groups, balanced lane/root/cut/noise grid, all four roles in same physical offset and same condition plus unrelated wide. Native FF rank8 same 122880 parameters and zero-init. Control reconstruct/CTC/foil/identity, risk adds exact intersection of relative complete path and fixed historical CAL numeric floor, with positive and negative budget balanced, unrelated query full path distinct; same-lane cross-family query negatives with all exact path intersections excluded on each clip. No hold input, selection, or threshold re-fit. Old wide TRAIN cache only.',base=F0['base'],teacher=F0['teacher'],capture_sha=sha(P/'capture-receipt.json'),schedule=schedule,names=names,lr=.0006,event_margin=.1,event_tau=.1,event_weight=1.,pos_weight=.5,neg_weight=.125,cross_query_weight_per_clip=.05,relative_margin=.2,ctc_weight=.15,margin_weight=.15,identity_weight=.02,old_floor={k:v for k,v in old.items()if k.startswith('base|')},wide_count=len(wide),complete_groups=len(groups),body_family_count=len(set(fam)),cross_query_alternatives_min=min(map(len,others.values())),cross_query_alternatives_max=max(map(len,others.values()))))
W={};WFU={}
for i in wide:
 for tag in ('clean','noise'):
  W[i,tag]=torch.tensor(WZ[f'{i}|{tag}']);WFU[i,tag]=torch.tensor(WF[f'{i}|{tag}'])
A=torch.cat([v[...,:512].reshape(-1,512)for v in itertools.chain(FUSED.values(),WFU.values())],0);sd=A.std(0,unbiased=False).clamp_min(.05);del A
G=load_large(V2/'large.pth');L=G.encoder.encoders[5];assert all(not p.requires_grad for p in G.parameters())
def stack(x):return L(x,chunk_size=-1,feature_mask=1.,attn_mask=None,src_key_padding_mask=torch.zeros((1,(len(x)+1)//2),dtype=torch.bool))
def head(z):return G.ctc_output(G.encoder.downsample_output(z).permute(1,0,2))
# Cache contract: verify every captured original final-stack output against its exact direct band before training.
with torch.no_grad():
 for k,x in X.items():assert torch.allclose(stack(x),FUSED[k][...,:512],atol=.001,rtol=0.)
 for k,x in W.items():assert torch.allclose(stack(x),WFU[k][...,:512],atol=.001,rtol=0.)
save('stack-noop-receipt.json',dict(forwards=len(X)+len(W),scope='All captured local and prior wide TRAIN input replayed against true cached direct band; max allowed abs 0.001.'))
O={}
for arm,aw in [('control',0.),('risk',1.)]:
 torch.manual_seed(1276);m=InternalAdapters(G,names,8);params=list(m.parameters());assert sum(p.numel()for p in params)==122880
 opt=torch.optim.AdamW(params,lr=.0006,weight_decay=.0001);hist=[];fw=0;pa=0;t=time.monotonic()
 for s,(j,off,tag,wi,k) in enumerate(schedule):
  p=groups[j];ps=qps[j];qs2=qps[k];th=old['base|'+p['lane']+'|'+p['band']];th2=old['base|'+groups[k]['lane']+'|'+groups[k]['band']];opt.zero_grad();vv=[]
  for role,i in enumerate(p['ids']+[wi]):
   if role<4:
    k=f'{i}|{off}|{tag}';x=X[k];z=FUSED[k];ref=FUSED[f'{i}|{off}|clean'];qs=[*ps,*qs2];own=role
   else:
    wt='clean'if tag=='clean'else'noise';x=W[i,wt];z=WFU[i,wt];ref=WFU[i,'clean'];qs=[wp[i],*ps,*qs2];own=0
   new=stack(x);fw+=1;y=torch.cat((new,z[...,512:]),dim=-1);assert torch.equal(y[...,512:],z[...,512:]);v=scores(head(y),torch.tensor([len(y)]),qs);pa+=2*len(qs);assert torch.isfinite(v).all()
   oth=torch.cat((v[:own],v[own+1:4]))if role<4 else v[:0];mar=F.relu(.2-v[own]+oth).mean() if len(oth)else v[own]*0
   rec=F.smooth_l1_loss((new-ref[...,:512])/sd,torch.zeros_like(new));ident=((new-z[...,:512])/sd).abs().mean();query=v[:4]if role<4 else v[1:5];cross=v[4:]if role<4 else v[5:]
   ev=event_loss(query,th,role==0);cx=event_loss(cross,th2,False);loss=(rec+.15*(-v[own])+.15*mar+.02*ident)/5+aw*((.5 if role==0 else .125)*ev+.05*cx);loss.backward()
   vv.append([float(t.detach())for t in (rec,-v[own],mar,ident,ev,event_evidence(query,th),cx,event_evidence(cross,th2))])
  gn=torch.nn.utils.clip_grad_norm_(params,3);assert torch.isfinite(gn);opt.step();hist.append(vv)
  if(s+1)%24==0:
   a=np.array(hist[-24:]);print(arm,s+1,a.mean((0,1)), 'posEv',a[:,0,5].mean(),'negEv',a[:,1:,5].mean(),flush=True)
   np.savez_compressed(P/(arm+'-progress.npz'),**{k:v.detach().numpy()for k,v in m.state_dict().items()})
 f=P/(arm+'.npz');np.savez_compressed(f,**{k:v.detach().numpy()for k,v in m.state_dict().items()});arr=np.asarray(hist)
 O[arm]=dict(sha=sha(f),params=sum(p.numel()for p in params),updates=len(hist),presentations=len(hist)*5,stack_forward=fw,head_forward=fw,paths=pa,first=arr[:24].mean((0,1)).tolist(),last=arr[-24:].mean((0,1)).tolist(),first_pos_e=float(arr[:24,0,5].mean()),last_pos_e=float(arr[-24:,0,5].mean()),first_neg_e=float(arr[:24,1:,5].mean()),last_neg_e=float(arr[-24:,1:,5].mean()),seconds=time.monotonic()-t);save(arm+'-history.json',dict(metrics=hist));m.close()
save('train-result.json',dict(arms=O,train_noop_stack_forward=len(X)+len(W),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
print('done',O,flush=True)
