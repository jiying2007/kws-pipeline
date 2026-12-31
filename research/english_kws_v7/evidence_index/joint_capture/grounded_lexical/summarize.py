import json,hashlib,collections,itertools
from pathlib import Path
import numpy as np
from metrics import words
P=Path(__file__).resolve().parent;J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
D=J(P/'board.json');Z=np.load(P/'audio.npz');assert sha(P/'audio.npz')==D['archive_sha'];board={r['key']:r for r in D['rows']};by_pair=collections.defaultdict(dict)
for r in D['rows']:
 assert H(Z[r['key']])==r['pcm_sha'];by_pair[r['pair']][r['role'],r['arm'],r['condition']]=r
mx=0;maxbody=0;snr=[];energy=collections.defaultdict(list);geometry=[]
for pair,q in by_pair.items():
 def pcm(i,a,c):return Z[q[i,a,c]['key']].astype(float)
 e=pcm(0,'original','5dB')-pcm(0,'original','clean')
 n=len(e)-6400;sl=slice(3200,3200+n)
 ref=np.concatenate([pcm(i,'original','clean')[sl]for i in (0,1)]);noise=np.tile(e[sl],2)
 snr.append(20*np.log10(np.linalg.norm(ref)/np.linalg.norm(noise)))
 for (i,a,c),r in q.items():
  if c!='5dB':continue
  b=pcm(i,a,'5dB')-pcm(i,a,'clean');mx=max(mx,int(abs(e-b).max()))
  if a=='body_absent':
   x,y=r['body_interval'];maxbody=max(maxbody,int(abs(pcm(i,a,'clean')[x:y]).max()))
   lo,hi=r['common_body_mask'];geometry.append(dict(pair=pair,role=i,root=r['root'],mask_samples=hi-lo,body_samples=y-x,collateral_samples=(hi-lo)-(y-x)))
  if a!='original':energy[r['root'],a].append(r['removed_energy']/max(1,r['reference_energy']))
assert mx<=1 and maxbody==0
models={};counts={}
for name,arr,field in [('w2v','w2v-post.npz','logit_sha'),('whisper','whisper-tokens.npz','token_sha'),('phone','phone-post.npz','posterior_sha')]:
 f=J(P/(name+'-receipt.json'));z=np.load(P/arr);assert sha(P/arr)==f['archive_sha'];rr={}
 for r in f['rows']:
  k=r['key'];assert board[k]['pcm_sha']==r['pcm_sha']and H(z[k])==r[field];rr[k]=r
 models[name]=rr;counts[name]=dict(actual=f['actual_examples'],model_sha=f['model_sha'],scope=f['scope'])
W,Hh,T=[models[x]for x in ('w2v','whisper','phone')]
def flags(r):
 k=r['key'];w,h=W[k],Hh[k];t=T.get(k)
 return dict(w_any=bool(set(words(w['decoded']))&{r['body'],r['foil_body']}),h_any=bool(set(words(h['decoded']))&{r['body'],r['foil_body']}),w_body=w['unique_body'],h_body=h['unique_body'],w_foil=w['unique_foil'],h_foil=h['unique_foil'],w_strict=w['body_correct'],h_strict=h['body_correct'],w_loc=w['located'],joint_unique=w['unique_body']and h['unique_body'],joint_loc=w['unique_body']and h['unique_body']and w['located'],joint_strict=w['body_correct']and h['body_correct'],relative=w['relative'],phone_available=t is not None,phone_unique=t is not None and t['body_unique'],phone_loc=t is not None and t['body_unique']and t['located'],triple_loc=t is not None and t['body_unique']and t['located']and w['unique_body']and w['located']and h['unique_body'])
def packet(rows):
 a=[flags(r)for r in rows];g=collections.defaultdict(dict)
 for r,f in zip(rows,a):g[r['pair']][r['role']]=f
 assert all(set(v)=={0,1}for v in g.values())
 return dict(n=len(rows),pairs=len(g),counts={k:sum(x[k]for x in a)for k in a[0]},complete={k:sum(all(x[k]for x in v.values())for v in g.values())for k in a[0]},roles={str(i):{k:sum(f[k]for r,f in zip(rows,a)if r['role']==i)for k in a[0]}for i in (0,1)})
aggregate={}
mask_pairs={x['pair']for x in D['maskplan']if x['reason']=='OK'}
for sub in ('all','masked_subset'):
 for root,cond,arm,contrast in itertools.product(('all','kitten','piper'),('clean','5dB'),('original','body_absent','carrier_sham'),('all','VB','RM','SZ')):
  q=[r for r in D['rows']if r['condition']==cond and r['arm']==arm and(root=='all'or r['root']==root)and(contrast=='all'or r['contrast']==contrast)and(sub=='all'or r['pair']in mask_pairs)]
  if q:aggregate['|'.join((sub,root,cond,arm,contrast))]=packet(q)
ground={}
for root,cond,contrast in itertools.product(('all','kitten','piper'),('clean','5dB'),('all','VB','RM','SZ')):
 rr=[];pair_scores=[]
 for pair in sorted(mask_pairs):
  q=by_pair[pair];r=q[0,'original',cond]
  if (root!='all'and r['root']!=root)or(contrast!='all'and r['contrast']!=contrast):continue
  role=[]
  for i in (0,1):
   org,absent,sham=[flags(q[i,a,cond])for a in ('original','body_absent','carrier_sham')]
   no_body_or_foil=not(absent['w_any']or absent['h_any'])
   role.append(dict(original=org['joint_loc'],sham=sham['joint_loc'],removed_assoc=absent['joint_unique'],removed_any=absent['w_any']or absent['h_any'],grounded=org['joint_loc'] and sham['joint_loc'] and no_body_or_foil,independent_phone=org['triple_loc']and sham['triple_loc']and no_body_or_foil))
  rr.append(role)
  v={}
  for a in ('original','body_absent','carrier_sham'):
   A=W[q[0,a,cond]['key']];B=W[q[1,a,cond]['key']];sA=A['score']-A['foil_score'];sB=B['foil_score']-B['score'];v[a]=(sA-sB,(sA+sB)/2,sA>0 and sB<0)
  pair_scores.append(v)
 if rr:
  keys=list(rr[0][0])
  ground['|'.join((root,cond,contrast))]=dict(pairs=len(rr),roles=2*len(rr),counts={k:sum(r[k]for p in rr for r in p)for k in keys},complete={k:sum(all(r[k]for r in p)for p in rr)for k in keys},ctc={a:dict(positive_delta=sum(p[a][0]>0 for p in pair_scores),complete=sum(p[a][2]for p in pair_scores),median_delta=float(np.median([p[a][0]for p in pair_scores])),median_midpoint=float(np.median([p[a][1]for p in pair_scores])))for a in('original','body_absent','carrier_sham')},delta_sham_minus_absent_median=float(np.median([p['carrier_sham'][0]-p['body_absent'][0]for p in pair_scores])))
# Naturalistic original outcomes cannot be filtered by teacher support.
result=dict(base='9ff5e6c9a38d71053ff02f797531ec79bcccdeaf',source_count=96,rows=len(board),mask_pairs_selected=len(D['maskplan']),mask_pairs_actual=len(mask_pairs),mask_missing=[q for q in D['maskplan']if q['reason']!='OK'],common_noise_max_lsb=mx,nominal_masked_body_max_lsb=maxbody,joint_snr_range=[float(min(snr)),float(max(snr))],energy={str(k):dict(n=len(v),median_ratio=float(np.median(v)))for k,v in energy.items()},collateral=dict(max_samples=max(r['collateral_samples']for r in geometry),median_samples=float(np.median([r['collateral_samples']for r in geometry])),n=len(geometry)),models=counts,aggregate=aggregate,ground=ground,actual_observer_examples=sum(x['actual']for x in counts.values()),scope='Exposed synthetic two-root diagnostic. All original items retained. Body-absent original/foil outputs are residual association, not hits. CTC localization approximate full-visible frame support; shared body mask may remove coarticulated carrier, equal-duration sham not energy-matched; lexical unequal-length paths may bias scores. No product FAR/FRR or model training.')
(P/'result.json').write_text(json.dumps(result,indent=2)+'\n')
print('counts',result['actual_observer_examples'],counts,'mask',result['mask_pairs_actual'],'noise',mx,'body max',maxbody,'snr',result['joint_snr_range'],'collateral',result['collateral'])
for k,v in aggregate.items():
 if k.startswith('all|') and k.endswith('|original|all'):print(k,v['n'],{a:v['counts'][a]for a in ('w_body','h_body','joint_unique','joint_loc','joint_strict','relative','triple_loc')},v['complete']['joint_loc'])
for k,v in ground.items():
 if k.endswith('|all'):print('ground',k,v)
