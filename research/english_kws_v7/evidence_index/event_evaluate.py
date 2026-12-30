"""Frozen prior physical boards and separately drawn novel-noise ordinary board; actual stack/head replay."""
import sys,json,hashlib,collections,time,resource
from pathlib import Path
import numpy as np,torch,torch.nn.functional as F
P=Path(__file__).resolve().parent;R=P.parent/'restore';V2=P.parent/'v1272';V3=P.parent/'v1273_fusion';OLD=R/'KWS-V1271-Large-Direct-Gradient';EX=R/'KWS-V1269-Teacher-Input-Adaptation/v1269_input_b'
sys.path[:0]=[str(V2),str(R/'KWS-V1134-V1142-ZIPA-Private-Evidence-20261228.zip/v1134/public')]
from native_large import load_large
from internal_adapter import InternalAdapters
from ipa_contract import canonical_ipa,target_ipa
J=lambda p:json.load(open(p));sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,x):(P/name).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
torch.set_num_threads(3);torch.set_num_interop_threads(1)
V={x.rsplit(' ',1)[0]:int(x.rsplit(' ',1)[1])for x in (OLD/'tokens.txt').read_text().splitlines()};IPA=J(R/'KWS-V1095-V1101-General-Phoneme-Pretraining-Private-20261227.zip/v1095/plan.json')['phone_map']['ipa'];E=V['▁'];enc=lambda q:tuple(V[c]for c in canonical_ipa(target_ipa(q,IPA),True))
old=J(OLD/'native/calibration.json')
def paths(y,n,ps):
 lp=y.double().transpose(0,1).expand(-1,len(ps),-1);length=n.repeat(len(ps));tl=torch.tensor([len(q)for q in ps])
 def c(pre):
  a=[(E,)+q if pre else q for q in ps];return -F.ctc_loss(lp,torch.tensor([v for q in a for v in q]),length,tl+int(pre),reduction='none',zero_infinity=False)
 return (torch.maximum(c(False),c(True))/tl).numpy()
G=load_large(V2/'large.pth');L=G.encoder.encoders[5];names=J(P/'train-freeze.json')['names'];T=J(P/'train-result.json');models={}
for arm in ('control','risk'):
 f=P/(arm+'.npz');assert sha(f)==T['arms'][arm]['sha'];m=InternalAdapters(G,names,8);m.load_state_dict({k:torch.tensor(v)for k,v in np.load(f).items()});m.active=False;models[arm]=m.eval()
def stack(x):return L(x,chunk_size=-1,feature_mask=1.,attn_mask=None,src_key_padding_mask=torch.zeros((1,(len(x)+1)//2),dtype=torch.bool))
def head(z):return G.ctc_output(G.encoder.downsample_output(z).permute(1,0,2))
arms=['base','control','risk'];F0=J(V3/'stack-hold-cache-receipt.json');H=J(P/'hold-receipt.json');scale=torch.tensor(np.load(V3/'route-direct.npz')['std'][:512])
save('eval-freeze.json',dict(scope='Exactly two previously exposed historical boards with immutable V1275 cached physical singleton inputs; additional same V1271 families under novel pre-frozen synthetic nonstationary noise draw (not new families), own clean matching. Fixed original CAL score floor, no fitting or retuning. Actual native final stack/head each candidate, pure synthetic ordinary research only.',teacher=J(P/'train-freeze.json')['teacher'],train_sha=sha(P/'train-result.json'),hold_freeze_sha=sha(P/'hold-freeze.json'),arms=arms,boards=['prior1271','prior1269B','novel_noise']))
counts=collections.Counter();results={};timing=collections.defaultdict(float);par=0.
for board,root in [('prior1271',OLD),('prior1269B',EX),('novel_noise',OLD)]:
 Q=J(root/'fresh-streams.json')['queries'];qps=[[enc(q)for q in a['paths']]for a in Q];qu=list(dict.fromkeys(q for ps in qps for q in ps));ix={q:j for j,q in enumerate(qu)};th=np.asarray([old['base|'+a['lane']+'|'+a['band']]for a in Q])
 if board=='novel_noise':
  rows=J(P/'hold-rows.json');f=P/'event-hold-cache.npz';assert sha(f)==H['cache_sha'];tags=['clean','hold'];counts['new_encoder_forward']+=H['encoder_forward'];counts['new_head_noop_forward']+=H['head_noop_forward'];counts['new_baseline_paths']+=H['paths']
 else:
  rows=J(V3/('route-'+board+'-rows.json'));f=V3/('stack-hold-'+board+'.npz');assert sha(f)==F0[board]['sha'];tags=['clean','noise'];counts['prior_encoder_cached']+=F0[board]['encoder_forward'];counts['prior_baseline_paths_cached']+=F0[board]['path_count']
 Z=np.load(f);base={t:Z['base|'+t]for t in tags};sc={t:{a:[]for a in arms}for t in tags};recon={a:[]for a in arms}
 for i,row in enumerate(rows):
  cl=torch.tensor(Z[f'{i}|clean|fused'])
  for tag in tags:
   x=torch.tensor(Z[f'{i}|{tag}|entry']);z=torch.tensor(Z[f'{i}|{tag}|fused']);n=torch.tensor([len(z)])
   with torch.no_grad():
    for m in models.values():m.active=False
    raw=stack(x);counts['stack_noop_forward']+=1;par=max(par,float((raw-z[...,:512]).abs().max()));assert par<.001
    for arm in arms:
     if arm=='base':zz=z;vec=base[tag][i].tolist()
     else:
      t=time.monotonic();models[arm].active=True;new=stack(x);models[arm].active=False;zz=torch.cat((new,z[...,512:]),dim=-1);assert torch.equal(zz[...,512:],z[...,512:]);yy=head(zz);timing[arm+'_stack_head']+=time.monotonic()-t
      counts['candidate_stack_forward']+=1;counts['candidate_head_forward']+=1;v=paths(yy,n,qu);counts['candidate_paths']+=2*len(qu);vec=[]
      for ps in qps:
       a=[float(v[ix[q]])for q in ps];vec.append(a[0]if a[0]>max(a[1:])else -np.inf)
     sc[tag][arm].append(vec)
     if tag!='clean':recon[arm].append(float(((zz[...,:512]-cl[...,:512])/scale).square().mean().sqrt()))
  if (i+1)%32==0:print(board,'rows',i+1,dict(counts),flush=True)
 result={}
 for tag in tags:
  for arm in arms:
   S=np.asarray(sc[tag][arm]);np.savez_compressed(P/(board+'-'+tag+'-'+arm+'-scores.npz'),scores=S)
   by=collections.defaultdict(list);falseq=set();stats=collections.defaultdict(collections.Counter)
   for i,r in enumerate(rows):
    for j,q in enumerate(Q):
     same=r['group']==q['group'];role=r['role'];cat=('pos'if role==0 else('sub','del','body')[role-1])if same else'other';by[r['origin'],j].append((i,cat,r['cross_supported']))
   for (o,j),v in by.items():
    ids=[x[0]for x in v];cat,qual=v[0][1:];l=Q[j]['lane'];win=np.isfinite(S[ids,j]);hit=S[ids,j]>=th[j];assert len(ids)==2
    stats[l+'|'+cat].update(n=1,qualified=int(qual),win_both=int(win.all()),hit_both=int(hit.all()),hit_any=int(hit.any()),qwin_both=int(qual and win.all()),qhit_both=int(qual and hit.all()))
    if cat!='pos'and hit.any():falseq.add(j)
   open0=collections.Counter();gr=collections.defaultdict(list)
   for (o,j),v in by.items():
    ids=[x[0]for x in v];cat,qual=v[0][1:]
    if cat=='pos'and qual:
     hit=bool((S[ids,j]>=th[j]).all()and j not in falseq);open0[Q[j]['lane']]+=int(hit);gr[j].append((o.split('|')[0].split('-')[0],hit))
   family=collections.defaultdict(collections.Counter)
   for j,g in gr.items():
    roots={x[0]for x in g};ok={x[0]for x in g if x[1]};family[Q[j]['lane']].update(groups=1,two_root=int(len(roots)>=2),two_root_open=int(len(ok)>=2))
   reg={}
   if board in ('prior1271','novel_noise'):
    c=J(V3/'summary.json')['deletion_regression'][0];ids=[i for i,r in enumerate(rows)if r['origin']==c['origin']];assert len(ids)==2
    reg=dict(hit_any=bool((S[ids,c['query']]>=th[c['query']]).any()),hit_both=bool((S[ids,c['query']]>=th[c['query']]).all()))
   result[tag+'|'+arm]=dict(strata={k:dict(v)for k,v in stats.items()},qualified_open_both=dict(open0),negative_query_count=len(falseq),family_coverage={k:dict(v)for k,v in family.items()},prior_deletion=reg)
 save(board+'-rows.json',rows);save(board+'-recon.json',{a:dict(mean_rmse=float(np.mean(v)),median_rmse=float(np.median(v)))for a,v in recon.items()});results[board]=result
 save('eval-result.json',dict(boards=results,counts=counts,stack_noop_max=par,timings=timing,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
 print(board,result,flush=True)
for m in models.values():m.close()
