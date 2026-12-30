"""Frozen model and direct-band repair: prior exposed ordinary two-board replay, no recalibration."""
import sys,json,hashlib,collections,time,resource
from pathlib import Path
import numpy as np,torch,torch.nn.functional as F
P=Path(__file__).resolve().parent;R=P.parent/'restore';V2=P.parent/'v1272';OLD=R/'KWS-V1271-Large-Direct-Gradient';EX=R/'KWS-V1269-Teacher-Input-Adaptation/v1269_input_b'
sys.path[:0]=[str(V2),str(R/'KWS-V1134-V1142-ZIPA-Private-Evidence-20261228.zip/v1134/public')]
from native_large import load_large
from zipa_frontend import fbank_native
from ipa_contract import canonical_ipa,target_ipa
from stack_entry import EntryResidual
from internal_adapter import InternalAdapters
J=lambda p:json.load(open(p));h=lambda x:hashlib.sha256(x.tobytes()).hexdigest();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,x): (P/name).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
torch.set_num_threads(3);torch.set_num_interop_threads(1)
V={x.rsplit(' ',1)[0]:int(x.rsplit(' ',1)[1])for x in (OLD/'tokens.txt').read_text().splitlines()};IPA=J(R/'KWS-V1095-V1101-General-Phoneme-Pretraining-Private-20261227.zip/v1095/plan.json')['phone_map']['ipa'];E=V['▁'];enc=lambda q:tuple(V[c]for c in canonical_ipa(target_ipa(q,IPA),True))
old=J(OLD/'native/calibration.json')
def paths(y,n,ps):
 lp=y.double().transpose(0,1).expand(-1,len(ps),-1);length=n.repeat(len(ps));tl=torch.tensor([len(p)for p in ps])
 def c(pre):
  a=[(E,)+q if pre else q for q in ps]
  return -F.ctc_loss(lp,torch.tensor([v for q in a for v in q]),length,tl+int(pre),reduction='none',zero_infinity=False)
 return (torch.maximum(c(False),c(True))/tl).numpy()
G=load_large(V2/'large.pth');L=G.encoder.encoders[5]
def head(x):return G.ctc_output(G.encoder.downsample_output(x).permute(1,0,2))
def run_stack(x,mask):return L(x,chunk_size=-1,feature_mask=1.,attn_mask=None,src_key_padding_mask=mask)
arms={'base':None};T=J(P/'stack-train-result.json')
d=np.load(P/'stack-entry.npz');assert sha(P/'stack-entry.npz')==T['arms']['entry']['sha'];entry=EntryResidual(torch.tensor(d['mean']),torch.tensor(d['std']));entry.load_state_dict({k:torch.tensor(v)for k,v in d.items()});arms['entry']=entry.eval()
d=np.load(P/'stack-ff.npz');assert sha(P/'stack-ff.npz')==T['arms']['ff']['sha'];ff=InternalAdapters(G,J(P/'stack-freeze.json')['names'],8);ff.load_state_dict({k:torch.tensor(v)for k,v in d.items()});ff.active=False;arms['ff']=ff.eval()
scale=torch.tensor(np.load(P/'route-direct.npz')['std'][:512])
save('stack-eval-freeze.json',dict(scope='Exact same V1274 historical two boards and all query slots, fixed original baseline CAL, no fitting. Replay validated captured native full clean/noisy singleton input and exact all-false mask contract, actual true final stack adapted output with other 512 frozen. Compare raw and PCM to V1274.',arms=list(arms),teacher=J(P/'stack-freeze.json')['teacher'],train_sha=sha(P/'stack-train-result.json'),boards=['prior1271','prior1269B']))
# Capture stage runs independently of training, preserving identical frozen PCM/head contract.
while not (P/'stack-hold-cache-receipt.json').exists():time.sleep(3)
CACH=J(P/'stack-hold-cache-receipt.json');counts=collections.Counter();timings=collections.defaultdict(float);all_results={}
for board,root in [('prior1271',OLD),('prior1269B',EX)]:
 D=J(root/'fresh-streams.json');Q=D['queries'];qps=[[enc(p)for p in q['paths']]for q in Q];qu=list(dict.fromkeys(p for ps in qps for p in ps));ix={p:j for j,p in enumerate(qu)};cut=np.asarray([old['base|'+q['lane']+'|'+q['band']]for q in Q]);rows=J(P/('route-'+board+'-rows.json'));f=P/('stack-hold-'+board+'.npz');cr=CACH[board];assert sha(f)==cr['sha'] and len(rows)==cr['rows'] and cr['head_noop_parity']==0. and max(cr['base_score_delta'].values())<.001
 Z=np.load(f);sc={k:{a:[]for a in arms}for k in ('clean','noise')};recon={a:[]for a in arms}
 counts['encoder_forward']+=cr['encoder_forward'];counts['head_noop_forward']+=cr['head_noop_forward'];counts['paths']+=cr['path_count']
 for i,r in enumerate(rows):
  cl=torch.tensor(Z[f'{i}|clean|fused'])
  for tag in ('clean','noise'):
   x=torch.tensor(Z[f'{i}|{tag}|entry']);z=torch.tensor(Z[f'{i}|{tag}|fused']);mask=torch.zeros((1,(len(x)+1)//2),dtype=torch.bool);n=torch.tensor([len(z)])
   with torch.no_grad():
    ff.active=False;raw=run_stack(x,mask);counts['stack_noop_forward']+=1
    assert torch.allclose(raw,z[...,:512],atol=.001,rtol=0.)
    for arm,m in arms.items():
     t=time.monotonic()
     if m is None:
      zz=z;vec=Z['base|'+tag][i].tolist()
     else:
      ff.active=arm=='ff';new=run_stack(entry(x) if arm=='entry'else x,mask);ff.active=False;counts['candidate_stack_forward']+=1;zz=torch.cat((new,z[...,512:]),dim=-1);assert torch.equal(zz[...,512:],z[...,512:]);yy=head(zz);counts['candidate_head_forward']+=1
      vs=paths(yy,n,qu);counts['paths']+=len(qu)*2;vec=[]
      for ps in qps:
       a=[float(vs[ix[p]])for p in ps];vec.append(a[0]if a[0]>max(a[1:])else -np.inf)
     timings[arm+'_stack_head_adapter']+=time.monotonic()-t;sc[tag][arm].append(vec)
     if tag=='noise':recon[arm].append(float(((zz[...,:512]-cl[...,:512])/scale).square().mean().sqrt()))
  if (i+1)%32==0:print(board,'rows',i+1,dict(counts),flush=True)
 result={}
 for tag in sc:
  for arm in arms:
   S=np.asarray(sc[tag][arm]);np.savez_compressed(P/('stack-'+board+'-'+tag+'-'+arm+'-scores.npz'),scores=S)
   by=collections.defaultdict(list);falseq=set();stats=collections.defaultdict(collections.Counter)
   for i,r in enumerate(rows):
    for j,q in enumerate(Q):
     same=r['group']==q['group'];role=r['role'];cat=('pos' if role==0 else ('sub','del','body')[role-1])if same else 'other';by[r['origin'],j].append((i,cat,r['cross_supported']))
   for (o,j),v in by.items():
    ids=[x[0] for x in v];cat,qual=v[0][1:];l=Q[j]['lane'];win=np.isfinite(S[ids,j]);hit=S[ids,j]>=cut[j]
    stats[l+'|'+cat].update(n=1,qualified=int(qual),win_both=int(win.all()),hit_both=int(hit.all()),hit_any=int(hit.any()),qwin_both=int(qual and win.all()),qhit_both=int(qual and hit.all()))
    if cat!='pos' and hit.any():falseq.add(j)
   open0=collections.Counter()
   for (o,j),v in by.items():
    ids=[x[0]for x in v];cat,qual=v[0][1:]
    if cat=='pos' and qual and (S[ids,j]>=cut[j]).all() and j not in falseq:open0[Q[j]['lane']]+=1
   result[tag+'|'+arm]=dict(strata={k:dict(v)for k,v in stats.items()},qualified_open_both=dict(open0),negative_query_count=len(falseq))
 save('stack-'+board+'-rows.json',rows);save('stack-'+board+'-recon.json',{a:dict(mean_rmse=float(np.mean(v)),median_rmse=float(np.median(v)))for a,v in recon.items()})
 all_results[board]=result
 save('stack-eval-result.json',dict(boards=all_results,counts=counts,timings=timings,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
 print(board,result,flush=True)
ff.close()
