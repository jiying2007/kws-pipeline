import json,hashlib,collections,itertools
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent/'v1320_grounded';J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
T=J(R/'board.json');D=J(P/'board.json');Z=np.load(P/'audio.npz');assert sha(P/'audio.npz')==D['archive_sha'];lookup={r['key']:r for r in D['rows']}
Q=J(P/'train-teacher-receipt.json');plan=J(P/'training-plan-receipt.json');S=J(P/'student-receipt.json');C=J(P/'continuous-receipt.json')
for sf,cf in [('blank-prior-receipt.json','blank-continuous-receipt.json'),('blank-weighted-receipt.json','blank-weighted-continuous-receipt.json')]:
 if (P/sf).exists()and(P/cf).exists():
  e=J(P/sf);assert e['vocab']==S['vocab'];S['results'].update(e['results']);C['results'].update(J(P/cf)['results'])
def ed(a,b):
 d=list(range(len(b)+1))
 for i,x in enumerate(a):
  e=[i+1]
  for j,y in enumerate(b):e.append(min(e[-1]+1,d[j+1]+1,d[j]+(x!=y)))
  d=e
 return d[-1]
A={r['key']:r for r in T['rows']if r['arm']=='original'};vocab=S['vocab'];results={}
def measure(rr,lookup):
 g=collections.defaultdict(dict)
 for r in rr:
  d=lookup[r['key']];g[d['pair']][d['role']]=r
 assert all(set(v)=={0,1}for v in g.values())
 keys=('exact','body','foil','unique_body','timely','relative')
 return dict(n=len(rr),pairs=len(g),counts={k:sum(r[k]for r in rr)for k in keys},complete={k:sum(all(r[k]for r in v.values())for v in g.values())for k in keys},role={str(i):{k:sum(r[k]and r['role']==i for r in rr)for k in keys}for i in (0,1)},blank_mean=float(np.mean([r['blank_rate']for r in rr])),nonblank_mean=float(np.mean([r['nonblank_count']for r in rr])),phone_edits=sum(ed([p.rstrip('012')for p in lookup[r['key']]['phones']],r['open_phones'])for r in rr),reference_phones=sum(len(lookup[r['key']]['phones'])for r in rr),early=sum(r['early']for r in rr),median_latency_ms=float(np.median([r['latency_ms']for r in rr if r['latency_ms']is not None]))if any(r['latency_ms']is not None for r in rr)else None)
for arm,m in S['results'].items():
 assert sha(P/(arm+'-model.pt'))==m['model_sha'];z=np.load(P/(arm+'-check-post.npz'));zz=np.load(P/(arm+'-train-post.npz'))
 for rr,q in ((m['check'],z),(m['train'],zz)):
  for r in rr:assert H(q[r['key']])==r['posterior_sha']
 a=dict(params=m['params'],updates=m['updates'],model_sha=m['model_sha'],model_bytes=(P/(arm+'-model.pt')).stat().st_size,loss_last=m['loss_last'],results={})
 for split,rr,lk in [('train',m['train'],A),('check',m['check'],lookup)]:
  for root,cond in itertools.product(('all','kitten','piper'),('clean','5dB')):
   q=[r for r in rr if r['condition']==cond and(root=='all'or r['root']==root)]
   a['results']['|'.join((split,root,cond))]=measure(q,lk)
 a['continuous']={}
 for r in C['results'][arm]:
  key=r['root']+'|'+r['condition'];a['continuous'][key]=dict(n_truth=r['n_truth'],hits=len(r['hits']),false=len(r['false']),early=len(r['early']),duration_s=r['samples']/16000,blank_rate=r['blank_rate'],host_nn_ms_per_s=r['host_nn_ms']/(r['samples']/16000),frames=r['frames'])
 for split,q in [('train',zz),('check',z)]:
  occ=collections.Counter()
  for key in q.files:occ.update(q[key].argmax(1).tolist())
  n=sum(occ.values());a[split+'_occupancy']=dict(frames=n,dominant=vocab[occ.most_common(1)[0][0]],dominant_fraction=occ.most_common(1)[0][1]/n,blank_fraction=occ[0]/n,distinct=len(occ))
 results[arm]=a
# Qualification distribution, no row exclusion.
qual={}
for root,cond in itertools.product(('all','kitten','piper'),('clean','5dB')):
 rr=[r for r in Q['rows']if A[r['key']]['condition']==cond and(root=='all'or A[r['key']]['root']==root)]
 qual[root+'|'+cond]=dict(n=len(rr),qualifies=sum(r['qualifies']for r in rr),weight_counts=dict(collections.Counter(str(r['pair_weight'])for r in rr)),role_qualified=[sum(r['qualifies']and A[r['key']]['role']==i for r in rr)for i in (0,1)])
teacher=J(P/'check-teacher-receipt.json');full={r['key']:r for r in teacher['full']};assert len(full)==128;full_summary={}
for root,cond in itertools.product(('all','kitten','piper'),('clean','5dB')):
 rr=[r for r in teacher['full']if lookup[r['key']]['condition']==cond and(root=='all'or lookup[r['key']]['root']==root)];g=collections.defaultdict(list)
 for r in rr:
  d=lookup[r['key']];assert H(Z[r['key']])==r['input_sha'];g[d['pair']].append(r)
 full_summary[root+'|'+cond]=dict(n=len(rr),unique=sum(r['unique_body']for r in rr),located=sum(r['unique_body']and r['located']for r in rr),strict=sum(r['body_correct']for r in rr),complete=sum(all(r['unique_body']and r['located']for r in p)for p in g.values()),pairs=len(g))
# Prefix availability diagnostic: no filtering by full teacher correctness.
g=collections.defaultdict(dict)
for q in teacher['prefix']:
 r=lookup[q['key']];x=Z[q['key']]
 if q['arm']=='authentic':assert H(x[:q['release']])==q['input_sha']
 else:
  cut=q['cut'];clean=Z[str(r['i'])+'|original|clean'].astype(float);res=x.astype(float)-clean;v=clean.copy();b=min(len(v),cut+160);v[cut:b]*=np.linspace(1.,0.,b-cut);v[b:]=0;neutral=np.rint(v+res).astype(np.int16);assert H(neutral[:q['release']])==q['input_sha']
 # Verify identical-input replay when documented; neutral suffix constructed before teacher scoring.
 g[q['key'],q['release']][q['arm']]=q
assert all(set(x)=={'authentic','neutral'}for x in g.values())
by=collections.defaultdict(list)
for (k,t),v in g.items():
 a,b=v['authentic'],v['neutral'];r=lookup[k];assert a['cut']==b['cut'];assert a['input_sha']==b['input_sha']if t<=a['cut'] else True
 by[k].append((t,a,b))
pre_rows=[]
for k,q in by.items():
 q.sort();r=lookup[k];end=r['body_interval'][1];pre=q[0];post=q[1:];fullhit=full[k]['unique_body']
 both=[t for t,a,b in post if a['unique_body']and b['unique_body']and 0<=t-end<=8000]
 st=[t for i,(t,a,b)in enumerate(post)if a['unique_body']and b['unique_body']and all(x['unique_body']and y['unique_body']for _,x,y in post[i:])and fullhit and 0<=t-end<=8000]
 pre_rows.append(dict(key=k,pair=r['pair'],root=r['root'],cond=r['condition'],role=r['role'],pre_any=pre[1]['unique_body']or pre[1]['unique_foil']or pre[2]['unique_body']or pre[2]['unique_foil'],both_by500=bool(both),stable_both_by500=bool(st),foil_any=any(a['unique_foil']or b['unique_foil']for _,a,b in post),continuation_disagreement=sum(a['unique_body']!=b['unique_body']for _,a,b in post),stable_ms=None if not st else (st[0]-end)/16,fullhit=fullhit))
prefix_summary={}
for root,cond in itertools.product(('all','kitten','piper'),('clean','5dB')):
 rr=[r for r in pre_rows if r['cond']==cond and(root=='all'or r['root']==root)];g=collections.defaultdict(list)
 for r in rr:g[r['pair']].append(r)
 keys=('pre_any','both_by500','stable_both_by500','foil_any','fullhit')
 prefix_summary[root+'|'+cond]=dict(n=len(rr),pairs=len(g),counts={k:sum(r[k]for r in rr)for k in keys},complete={k:sum(all(r[k]for r in p)for p in g.values())for k in keys},continuation_disagreement=sum(r['continuation_disagreement']for r in rr),stable_ms=[r['stable_ms']for r in rr])
res=dict(base='22089dcc69409dc18a11153fbc6e3c1d19700514',train_count=len(A),check_count=len(D['rows']),teacher_qualification=qual,teacher_train_actual=Q['actual_examples'],teacher_train_reused=Q['reused'],teacher_check_actual=teacher['actual_examples'],teacher_check_full=full_summary,prefix=prefix_summary,students=results,plan=plan,train_teacher_receipt_sha=sha(P/'train-teacher-receipt.json'),check_teacher_receipt_sha=sha(P/'check-teacher-receipt.json'),scope='Synthetic ordinary phone-sequence training, independent families/voices relative TRAIN, no target audio or device acceptance. Ground-truth renderer intervals only used to quantify time. No fitted CHECK thresholds, no model promotion.')
(P/'result.json').write_text(json.dumps(res,indent=2)+'\n')
print('teacher train',qual,'check',full_summary,'prefix',prefix_summary)
for arm,r in results.items():
 print(arm,r['params'],r['updates'],[(k,v['n'],v['counts']['unique_body'],v['counts']['timely'],v['blank_mean'],v['counts']['relative'],v['phone_edits'])for k,v in r['results'].items()if '|all|'in k],r['continuous'])
