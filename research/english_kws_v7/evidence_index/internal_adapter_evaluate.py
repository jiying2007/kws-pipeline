"""Replay prior frozen ordinary board, old floor and independent CAL; all true native forward."""
import sys,json,hashlib,collections,time,resource
from pathlib import Path
import numpy as np,torch,torch.nn.functional as F
from native_large import load_large
from internal_adapter import InternalAdapters
P=Path(__file__).resolve().parent;R=P.parent/'restore'
OLD=R/'KWS-V1271-Large-Direct-Gradient';C0=R/'KWS-V1256-Noise-Endpoint-Acoustic-Ablation'
sys.path[:0]=[str(R/'KWS-V1134-V1142-ZIPA-Private-Evidence-20261228.zip/v1134/public'),str(R/'KWS-V1244-Wide-CTC-Length-Calibration/v1244_wide')]
from zipa_frontend import fbank_native
from ipa_contract import canonical_ipa,target_ipa
from length_contract import contrastive,strict_cutoff
J=lambda p:json.load(open(p)); h=lambda x:hashlib.sha256(x.tobytes()).hexdigest();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,x): (P/name).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
torch.set_num_threads(3);torch.set_num_interop_threads(1)
V={x.rsplit(' ',1)[0]:int(x.rsplit(' ',1)[1])for x in (OLD/'tokens.txt').read_text().splitlines()};IPA=J(R/'KWS-V1095-V1101-General-Phoneme-Pretraining-Private-20261227.zip/v1095/plan.json')['phone_map']['ipa'];E=V['▁'];enc=lambda q:tuple(V[c]for c in canonical_ipa(target_ipa(q,IPA),True))
old=J(OLD/'native/eval-freeze.json')['old_thresholds'];oldcal=J(OLD/'native/calibration.json')
def items(board):
 if board=='cal':
  a=J(C0/'streams.json');assert sha(C0/'streams.npz')==a['stream_sha'];Z=np.load(C0/'streams.npz');q=a['parts']['cal']['queries'];out=[]
  for r in a['parts']['cal']['streams']:
   p=Z[r['key']];assert h(p)==r['sha']
   for s in r['slots']:out.append((s,p[s['start']:s['end']],0))
  return q,out
 d=J(OLD/'fresh-streams.json');assert sha(OLD/'fresh-streams.npz')==d['sha'];Z=np.load(OLD/'fresh-streams.npz');out=[]
 for r in d['streams']:
  cl=Z['paired|'+r['key']].astype(np.float64);nz=Z['noise|'+r['key']].astype(np.float64)
  assert h(Z['paired|'+r['key']])==r['sha_paired'] and h(Z['noise|'+r['key']])==r['sha_noise']
  for s in r['slots']:
   lo,end=s['start'],s['end'];x=cl[lo:end];n=nz[lo:end]-x
   gain=0 if board=='clean' else np.sqrt(np.mean(x*x)/max(np.mean(n*n),1e-20))*10**(-int(board[-2:])/20)
   scale=min(1.,32760/max(1.,float(np.max(abs(x+gain*n)))))
   for off in (0,160) if board=='fresh10' else (0,):
    cut=end+16*off;p=np.clip(np.rint((cl[lo:cut]+gain*(nz[lo:cut]-cl[lo:cut]))*scale),-32768,32767).astype(np.int16)
    out.append((s,p,off))
 return d['queries'],out
def paths(y,n,ps):
 # Double precision exact CTC forward; repeated all path variants in one batch.
 lp=y.double().transpose(0,1).expand(-1,len(ps),-1);length=n.repeat(len(ps));tl=torch.tensor([len(p)for p in ps])
 def c(pre):
  a=[(E,)+q if pre else q for q in ps]
  return -F.ctc_loss(lp,torch.tensor([v for q in a for v in q]),length,tl+int(pre),reduction='none',zero_infinity=False)
 return (torch.maximum(c(False),c(True))/tl).numpy()
freeze=J(P/'freeze.json');names=freeze['names'];G=load_large(P/'large.pth');A=InternalAdapters(G,names)
arms=['base','unanchored','anchored'];weights={}
for arm in arms[1:]:
 f=P/(arm+'.npz');assert sha(f)==J(P/(arm+'.json'))['sha'];weights[arm]={k:torch.tensor(v) for k,v in np.load(f).items()}
counts=collections.Counter();results={};cuts={};parity={};timings={}
save('eval-freeze.json',dict(boards=['fresh10','clean'],arms=arms,old_floor=old,scope='Previously frozen historical ordinary boards only; no fitting except conservative same independent CAL; physical 0/+160ms; base 24 actual replay and verified exact historical C score reuse for other fresh10 rows; preselected context 0, both roots, all four roles, all 18 queries; fixed baseline CAL thresholds, no candidate calibration; no new target or event FAR.'))
for b in ('fresh10','clean'):
 Q,L0=items(b);selected=[i for i,(slot,p,off) in enumerate(L0) if slot['group']%2==0];L=[L0[i] for i in selected];qps=[[enc(p)for p in q['paths']]for q in Q];qu=list(dict.fromkeys(p for ps in qps for p in ps));ix={p:j for j,p in enumerate(qu)};rows=[];sc={a:[]for a in arms}
 for arm in arms:
  if arm!='base':A.load_state_dict(weights[arm])
  A.active=arm!='base'
  run_seconds=0.;audio_seconds=0.;actual=0
  for i,(s,p,off) in enumerate(L):
   if b=='fresh10' and arm=='base' and i>=24:
    sc[arm].append(np.load(OLD/'native'/(b+'-base-scores.npz'))['scores'][selected[i]].tolist());rows.append(dict(origin=s['origin'],group=s['group'],role=s['role'],lane=s['lane'],cross_supported=s['cross_supported'],offset=off,pcm_sha=h(p)));counts['historical_base_reuse']+=1;continue
   f=fbank_native(p)
   with torch.no_grad():
    t=time.monotonic();y,n=G(torch.tensor(f[None]),torch.tensor([len(f)]));run_seconds+=time.monotonic()-t;audio_seconds+=len(p)/16000;actual+=1;v=paths(y,n,qu)
   counts['forward']+=1;counts['paths']+=2*len(qu)
   z=[]
   for qs in qps:
    vv=[float(v[ix[q]]) for q in qs];z.append(contrastive(vv[0],vv[1:]))
   sc[arm].append(z)
   if arm=='base':rows.append(dict(origin=s['origin'],group=s['group'],role=s['role'],lane=s['lane'],cross_supported=s['cross_supported'],offset=off,pcm_sha=h(p)))
   if (i+1)%32==0:print(b,arm,i+1,flush=True)
  np.savez_compressed(P/(b+'-'+arm+'-scores.npz'),scores=np.asarray(sc[arm]));timings[b+'|'+arm]=dict(seconds=run_seconds,audio_seconds=audio_seconds,actual_forward=actual,ms_per_audio_sec=1000*run_seconds/audio_seconds)
 if b in ('cal','fresh10'):
  before=J(OLD/'native'/(b+'-rows.json'));assert [x['pcm_sha']for x in rows]==[before[i]['pcm_sha']for i in selected]
  v0=np.load(OLD/'native'/(b+'-base-scores.npz'))['scores'][selected];v1=np.asarray(sc['base']);finite=np.isfinite(v0)&np.isfinite(v1)
  parity[b]=dict(max_delta=float(np.max(np.abs(v0[finite]-v1[finite]))),finite_mask_disagree=int(np.count_nonzero(np.isfinite(v0)!=np.isfinite(v1))))
  assert parity[b]['max_delta']<.001 and parity[b]['finite_mask_disagree']==0,parity
  save('eval-parity.json',parity)
 if b=='cal':
  for arm in arms:
   for l in 'AB':
    for band in ('short','long'):
     neg=[sc[arm][i][j] for i,r in enumerate(rows) for j,q in enumerate(Q) if q['lane']==l and q['band']==band and not(r['role']==0 and r['group']==q['group'])]
     v=strict_cutoff(neg);k=l+'|'+band;cuts[arm+'|'+k]=max(old[k],v)if v is not None else old[k]
  # Retain baseline exact original C-derived threshold: avoids float-roundoff changing operating point.
  for k in old:cuts['base|'+k]=oldcal['base|'+k]
  save('calibration.json',cuts)
 for arm in arms:
  for k in old:cuts[arm+'|'+k]=oldcal['base|'+k]
  S=sc[arm];summary=collections.defaultdict(collections.Counter);hits={};false_queries=set()
  for i,r in enumerate(rows):
   group=r['group'];off=r['offset']
   for j,q in enumerate(Q):
    l=q['lane'];k=l+'|'+q['band'];pos=r['role']==0 and group==q['group'];hit=S[i][j]>=cuts[arm+'|'+k]
    summary[f'{l}|{off}'].update(pos=int(pos),qual=int(pos and r['cross_supported']),hits=int(pos and hit),qual_hit=int(pos and r['cross_supported'] and hit),false=int(not pos and hit))
    if not pos and hit:false_queries.add(j)
    if pos and r['cross_supported']:hits.setdefault((r['origin'],j),{})[off]=bool(hit)
  stable=collections.Counter();stable_open=collections.Counter();den=collections.Counter()
  for (_,j),hh in hits.items():
   k=Q[j]['lane'];den[k]+=1;stable[k]+=int(all(hh.values()));stable_open[k]+=int(all(hh.values()) and j not in false_queries)
  results[b+'|'+arm]=dict(summary={k:dict(v)for k,v in summary.items()},stable=dict(stable),stable_open=dict(stable_open),qualified=dict(den),false_queries=len(false_queries))
 save(b+'-rows.json',rows);save('eval-result.json',dict(results=results,counts=counts,parity=parity,host_timings=timings,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss));print(b,results,flush=True)
A.close()
