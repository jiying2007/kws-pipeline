"""Frozen model and direct-band repair: prior exposed ordinary two-board replay, no recalibration."""
import sys,json,hashlib,collections,time,resource
from pathlib import Path
import numpy as np,torch,torch.nn.functional as F
P=Path(__file__).resolve().parent;R=P.parent/'restore';V2=P.parent/'v1272';OLD=R/'KWS-V1271-Large-Direct-Gradient';EX=R/'KWS-V1269-Teacher-Input-Adaptation/v1269_input_b'
sys.path[:0]=[str(V2),str(R/'KWS-V1134-V1142-ZIPA-Private-Evidence-20261228.zip/v1134/public')]
from native_large import load_large
from zipa_frontend import fbank_native
from ipa_contract import canonical_ipa,target_ipa
from route_adapter import RouteAdapter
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
G=load_large(V2/'large.pth');cap={};hook=G.encoder.downsample_output.register_forward_pre_hook(lambda mod,args:cap.update(fused=args[0].detach().clone()))
def head(x):return G.ctc_output(G.encoder.downsample_output(x).permute(1,0,2))
arms={'base':None};T=J(P/'route-train-result.json')
for a,cross in [('direct',False),('cross',True)]:
 f=P/('route-'+a+'.npz');assert sha(f)==T['arms'][a]['sha'];d=np.load(f);m=RouteAdapter(torch.tensor(d['mean']),torch.tensor(d['std']),cross);m.load_state_dict({k:torch.tensor(v)for k,v in d.items()});arms[a]=m.eval()
save('route-eval-freeze.json',dict(scope='Historical V1271 context0 all 18 queries + V1269 supplemental B full board all 12 queries. Same matched clean/noise physical 0/+160 crops, no tuning or calibration, fixed original base CAL. Both complete/open and per physical negative event strata. Baseline fused oracle parity on V1271, no new target.',arms=list(arms),teacher=J(P/'route-freeze.json')['teacher'],train_sha=sha(P/'route-train-result.json'),boards=['prior1271','prior1269B']))
counts=collections.Counter();timings=collections.defaultdict(float);all_results={};before=np.load(P/'scores.npz')['scores'];p0=J(P/'rows.json')
for board,root in [('prior1271',OLD),('prior1269B',EX)]:
 D=J(root/'fresh-streams.json');Z=np.load(root/'fresh-streams.npz');assert sha(root/'fresh-streams.npz')==D['sha'];Q=D['queries'];qps=[[enc(p)for p in q['paths']]for q in Q];qu=list(dict.fromkeys(p for ps in qps for p in ps));ix={p:j for j,p in enumerate(qu)};cut=np.asarray([old['base|'+q['lane']+'|'+q['band']]for q in Q]);rows=[];sc={k:{a:[]for a in arms }for k in ('clean','noise')};recon={a:[]for a in arms}
 for r in D['streams']:
  cl=Z['paired|'+r['key']].astype(np.float64);nz=Z['noise|'+r['key']].astype(np.float64)
  assert h(Z['paired|'+r['key']])==r['sha_paired'] and h(Z['noise|'+r['key']])==r['sha_noise']
  for s in r['slots']:
   if board=='prior1271' and s['group']%2:continue
   lo,end=s['start'],s['end'];x=cl[lo:end];n=nz[lo:end]-x;gain=np.sqrt(np.mean(x*x)/max(np.mean(n*n),1e-20))*10**(-10/20)
   s0=min(1.,32760/max(1.,float(np.max(abs(x)))));s1=min(1.,32760/max(1.,float(np.max(abs(x+gain*n)))))
   for off in (0,160):
    stop=end+16*off;C=np.clip(np.rint(cl[lo:stop]*s0),-32768,32767).astype(np.int16);N=np.clip(np.rint((cl[lo:stop]+gain*(nz[lo:stop]-cl[lo:stop]))*s1),-32768,32767).astype(np.int16)
    rows.append(dict(origin=s['origin'],group=s['group'],role=s['role'],lane=s['lane'],offset=off,cross_supported=s['cross_supported'],clean_pcm_sha=h(C),noise_pcm_sha=h(N)))
    pair={}
    for tag,pcm in [('clean',C),('noise',N)]:
     f=torch.tensor(fbank_native(pcm)[None])
     with torch.no_grad():
      t=time.monotonic();y,n=G(f,torch.tensor([f.shape[1]]));timings['encoder']+=time.monotonic()-t;counts['encoder_forward']+=1;z=cap['fused'];pair[tag]=z
      for arm,m in arms.items():
       t=time.monotonic()
       if m is None:yy=y;zz=z
       else:
        zz=m(z);assert torch.equal(zz[...,512:],z[...,512:]);yy=head(zz);counts['candidate_head_forward']+=1
       timings[arm+'_head_adapter']+=time.monotonic()-t
       v=paths(yy,n,qu);counts['paths']+=len(qu)*2
       vec=[]
       for ps in qps:
        a=[float(v[ix[p]])for p in ps];vec.append(a[0]if a[0]>max(a[1:])else -np.inf)
       sc[tag][arm].append(vec)
       if tag=='noise':recon[arm].append(float(((zz[...,:512]-pair['clean'][...,:512])/arms['direct'].std[:512]).square().mean().sqrt()))
    if len(rows)%32==0:print(board,'rows',len(rows),dict(counts),flush=True)
 if board=='prior1271':
  assert [(x['clean_pcm_sha'],x['noise_pcm_sha'])for x in rows]==[(x['clean_pcm_sha'],x['noise_pcm_sha'])for x in p0]
  for tag,mask in [('noise',0),('clean',7)]:
   a=np.array(sc[tag]['base']);b=before[mask];ok=np.isfinite(a)&np.isfinite(b);assert np.array_equal(np.isfinite(a),np.isfinite(b)) and np.max(np.abs(a[ok]-b[ok]))<.001
 result={}
 for tag in sc:
  for arm in arms:
   S=np.asarray(sc[tag][arm]);np.savez_compressed(P/('route-'+board+'-'+tag+'-'+arm+'-scores.npz'),scores=S)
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
 save('route-'+board+'-rows.json',rows);save('route-'+board+'-recon.json',{a:dict(mean_rmse=float(np.mean(v)),median_rmse=float(np.median(v)))for a,v in recon.items()})
 all_results[board]=result
 save('route-eval-result.json',dict(boards=all_results,counts=counts,timings=timings,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
 print(board,result,flush=True)
hook.remove()
