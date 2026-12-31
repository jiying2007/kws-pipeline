import json,hashlib,collections,time
from pathlib import Path
import numpy as np
from cues import features
P=Path(__file__).resolve().parent;J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
D=J(P/'board.json');Z=np.load(P/'full.npz');F=np.load(P/'features.npz');assert sha(P/'full.npz')==D['full_sha']and sha(P/'features.npz')==D['features_sha']
R=J(P/'mbfa-grid-receipt.json');M=np.load(P/'mbfa-grid.npz');assert sha(P/'mbfa-grid.npz')==R['archive_sha'];lookup={r['key']:r for r in D['rows']};token=R['tokens'];V,B=token.index('v'),token.index('b')
g=collections.defaultdict(dict);l=collections.defaultdict(list);cue={};snr=[];pairs={}
for r in D['rows']:
 k=r['key'];assert H(Z[k])==r['pcm_sha']and H(F[k])==r['features_sha'] and H(F[k+'|release'])==r['release_sha']
 g[r['origin']][r['condition']]=r
 if r['condition']=='clean':
  role='V'if r['role']==0 else'B';a=r['cue']['frication'if role=='V'else'release'];q=cue.setdefault(role,dict(total=0,available=0,abs_shift=[]));q['total']+=1
  if a is not None:q['available']+=1;q['abs_shift'].append(abs(a-sum(r['span'])//2))
for z in g.values():
 a,b,c=[Z[z[k]['key']].astype(float)for k in ('clean','10dB','5dB')];e=b-a;f=c-a;sl=slice(3200,3200+z['clean']['samples'])
 snr.append([20*np.log10(np.linalg.norm(a[sl])/np.linalg.norm(e[sl])),20*np.log10(np.linalg.norm(a[sl])/np.linalg.norm(f[sl])),np.dot(e,f)/(np.linalg.norm(e)*np.linalg.norm(f))])
for r in R['rows']:
 k=r['key'];d=lookup[k];x=M[k];t=M[k+'|release'];assert H(x)==r['posterior_sha'] and H(t)==r['release_sha']
 # Retrospective nearest proxy mark on label-independent inference grid; not event matcher.
 i=int(np.argmin(abs(t-960-sum(d['span'])//2)));s=float(x[i,V]-x[i,B]);k=(d['part'],d['root'],d['position'],d['family'],d['condition'],d['source'],d['carrier']);v=pairs.setdefault(k,{})
 assert d['role'] not in v;v[d['role']]=s
assert all(set(v)=={0,1}for v in pairs.values())
for k,v in pairs.items():
 part,root,pos,fam,cond,source,carrier=k
 l[part,root,pos,cond].append((v[0],v[1]))
 l[part,'all','all',cond].append((v[0],v[1]))
paired={}
for k,v in l.items():
 a=np.array(v);paired['|'.join(k)]=dict(n=len(a),positive_delta=int(sum(a[:,0]>a[:,1])),complete=int(sum((a[:,0]>0)&(a[:,1]<0))),both_positive=int(sum((a[:,0]>0)&(a[:,1]>0))),median_delta=float(np.median(a[:,0]-a[:,1])),median_midpoint=float(np.median(a.mean(1))))
O=J(P/'strong-observer-receipt.json');Q=np.load(P/'strong-observer-post.npz');assert sha(P/'strong-observer-post.npz')==O['archive_sha'];G=collections.defaultdict(list)
for r in O['rows']:
 k=r['key'];d=lookup[k];assert H(Q[k])==r['posterior_sha']and r['pcm_sha']==d['pcm_sha']
 for role,position,root,part in [(str(d['role']),d['position'],d['root'],d['part']),('all','all','all','all'),(str(d['role']),'all','all','all')]:
  G[(part,root,position,role,d['condition'])].append((r,d))
observer={}
for k,v in G.items():
 support=[(r,d)for r,d in v if r['anchor']is not None];a=[];b=[];c=[]
 for r,d in support:
  mid=sum(d['span'])//2;offset=-740 if d['root']=='kitten'else -412;a.append(abs(r['anchor']-(mid-offset)));b.append(abs(r['anchor']-mid))
  q=d['cue']['frication'if d['role']==0 else 'release']
  if q is not None:c.append(abs(r['anchor']-q))
 med=lambda x:float(np.median(x))if x else None
 observer['|'.join(k)]=dict(n=len(v),supported=len(support),native_center_error=med(a),corrected_center_error=med(b),cue_error=med(c),cue_n=len(c))
for a in cue.values():a['over60ms']=int(sum(v>960 for v in a['abs_shift']));a['median_shift']=float(np.median(a.pop('abs_shift')))
x=np.array(snr);rng=np.random.default_rng(1318);y=rng.normal(size=16000)*.03
for i in range(3):features(y)
st=time.monotonic()
for i in range(20):features(y)
elapsed=(time.monotonic()-st)/20*1000
res=dict(base='2cbbc09b9eddd3475a559f28a7fb5ba08ef2078f',source_count=len(g),unique_pcm=len({r['sha']for r in D['rows']}),windows=sum(len(F[r['key']])for r in D['rows']),mbfa_examples=R['actual_examples'],strong_examples=O['actual_examples'],noise_stats=dict(ten_db_minmax=[float(x[:,0].min()),float(x[:,0].max())],five_db_minmax=[float(x[:,1].min()),float(x[:,1].max())],residual_cos_min=float(x[:,2].min())),cue=cue,paired=paired,observers=observer,train=J(P/'train-result.json'),calibration=J(P/'calibrate-result.json'),host_feature_ms_per_second=elapsed)
(P/'result.json').write_text(json.dumps(res,indent=2)+'\n');print('counts',res['source_count'],res['unique_pcm'],res['windows'],res['mbfa_examples'],res['strong_examples']);print('noise',res['noise_stats'],'cue',cue,'feature_ms',elapsed);print('observer',[(k,v)for k,v in observer.items()if k.startswith('all|all|all|')]);print('paired check',[(k,v)for k,v in paired.items()if k.startswith('check|all|all|')])
