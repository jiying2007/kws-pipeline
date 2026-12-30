import json,hashlib,collections
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;OLD=P.parent/'restore/KWS-V1271-Large-Direct-Gradient';V=P.parent/'v1272'
J=lambda p:json.load(open(p));h=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
Q=J(OLD/'fresh-streams.json')['queries'];C=J(OLD/'native/calibration.json');rows=J(P/'rows.json');r=J(P/'receipt.json');assert h(P/'scores.npz')==r['score_sha'];z=np.load(P/'scores.npz');S=z['scores'];F=z['full'];M=z['margins'];assert S.shape==(8,len(rows),len(Q))
cut=np.asarray([C['base|'+q['lane']+'|'+q['band']]for q in Q]);out={};pairs=collections.defaultdict(list);pos={'A':[],'B':[]}
for i,r in enumerate(rows):
 for j,q in enumerate(Q):
  same=r['group']==q['group'];role=r['role'];cat=('pos' if role==0 else ('sub','del','body')[role-1])if same else 'other'
  pairs[(r['origin'],j)].append((i,cat,r['cross_supported']))
for (origin,j),v in pairs.items():
 assert len(v)==2 and v[0][1:]==v[1][1:] and rows[v[0][0]]['offset']==0 and rows[v[1][0]]['offset']==160
 if v[0][1]=='pos' and v[0][2]:pos[Q[j]['lane']].append(([v[0][0],v[1][0]],j))
for mask in range(8):
 cnt=collections.defaultdict(collections.Counter);falseq=set();out[str(mask)]={}
 for (orig,j),v in pairs.items():
  ids=[x[0]for x in v];cat,qual=v[0][1:];lane=Q[j]['lane'];win=np.isfinite(S[mask,ids,j]);hit=S[mask,ids,j]>=cut[j]
  d=cnt[lane+'|'+cat];d.update(n=1,qualified=int(qual),win_both=int(win.all()),hit_both=int(hit.all()),hit_any=int(hit.any()),qwin_both=int(qual and win.all()),qhit_both=int(qual and hit.all()))
  if cat!='pos' and hit.any():falseq.add(j)
 for l,v in pos.items():out[str(mask)][l]=dict(n=len(v),win_both=sum(bool(np.isfinite(S[mask,ids,j]).all())for ids,j in v),hit_both=sum(bool((S[mask,ids,j]>=cut[j]).all())for ids,j in v),open_both=sum(bool((S[mask,ids,j]>=cut[j]).all() and j not in falseq)for ids,j in v),negative_query_count=sum(Q[j]['lane']==l for j in falseq))
 out[str(mask)]['strata']={k:dict(v)for k,v in cnt.items()}
# Complete path signed margin shifts, only all-finite pairs, with all visible cuts (two per physical slot).
delta={}
for l,v in pos.items():
 ids=[(i,j)for pair,j in v for i in pair]
 a=np.array([[M[m,i,j]for i,j in ids]for m in range(8)]);ok=np.isfinite(a).all(0);b=a[:,ok];assert b.shape[1]
 effects={}
 for bit in range(3):
  pairs_m=[(m,m+(1<<bit))for m in range(8)if not m&(1<<bit)];d=np.array([b[hi]-b[lo]for lo,hi in pairs_m])
  effects[str(bit)]=dict(mean=float(d.mean()),median=float(np.median(d)),positive_fraction=float((d>0).mean()),alone_mean=float((b[1<<bit]-b[0]).mean()),leave_noisy_mean=float((b[7]-b[7^(1<<bit)]).mean()))
 delta[l]=dict(finite_cut_count=int(ok.sum()),total_cut_count=len(ids),mean_margin=[float(v)for v in b.mean(1)],median_margin=[float(v)for v in np.median(b,axis=1)],effects=effects)
# Locate V1272 newly persistent deletion and evaluate all masks, no tuning.
P0=J(V/'fresh10-rows.json');assert [i['noise_pcm_sha']for i in rows]==[i['pcm_sha']for i in P0]
V2={a:np.load(V/('fresh10-'+a+'-scores.npz'))['scores'] for a in ('base','unanchored','anchored','paired')};control=[]
for (orig,j),v in pairs.items():
 if v[0][1]!='del':continue
 ids=[x[0]for x in v]
 if not (V2['base'][ids,j]>=cut[j]).all() and all((V2[a][ids,j]>=cut[j]).all()for a in ('unanchored','anchored','paired')):
  control.append(dict(origin=orig,query=j,lane=Q[j]['lane'],mask_hit_both=[bool((S[m,ids,j]>=cut[j]).all())for m in range(8)],mask_hit_any=[bool((S[m,ids,j]>=cut[j]).any())for m in range(8)]))
assert len(control)==1,control
p=dict(mask=out,margin=delta,deletion_regression=control)
(P/'summary.json').write_text(json.dumps(p,indent=2,allow_nan=False)+'\n')
for m,v in out.items():print(m,v['A'],v['B'],v['strata']['B|del'])
print('margin',delta); print('deletion regression',control)
