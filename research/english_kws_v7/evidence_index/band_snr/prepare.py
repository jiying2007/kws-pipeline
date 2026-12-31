"""Pair-shared exact spectral controls on old TRAIN and fresh held PCM."""
import collections,json,hashlib
from pathlib import Path
import numpy as np
from band_control import make_noise,metrics
P=Path(__file__).resolve().parent;R=P.parent;C=R/'v1327_context_diversity';J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
def main():
 rows=[];out={};pairs=[];old=J(C/'board.json');z=np.load(C/'audio.npz');assert sha(C/'audio.npz')==old['archive_sha'];g=collections.defaultdict(dict)
 for r in old['rows']:
  if r['split']in ('HH','TH')and r['condition']=='clean':g[r['split'],r['pair']][r['role']]=r
 def make(g,old_mode):
  for j,(k,rs)in enumerate(sorted(g.items())):
   assert set(rs)=={0,1};r0,r1=rs[0],rs[1];s=r0['split']
   if old_mode:
    a=[z[r['key']]for r in (r0,r1)]
    assert all(H(x)==r['pcm_sha']for x,r in zip(a,(r0,r1)))
    x=[v.astype(float)for v in a];N=len(x[0]);span=[r['body_interval']for r in (r0,r1)];pair=r0['pair']
   else:
    n=max(r['samples']for r in rs.values());N=n+6400;x=[np.pad(raw[rs[i]['key']].astype(float),(3200,N-3200-rs[i]['samples']))for i in (0,1)];span=[[3200+a for a in rs[i]['body_span']]for i in (0,1)];pair=j
   assert len(x[0])==len(x[1]);sl=slice(3200,N-3200)
   noise,ratios=make_noise(x,span,sl,[1328001 if old_mode else 1328002,pair], [0]if old_mode else[-5,0])
   if old_mode:noise.pop('white_match0')
   gain=min(1.,.98*32767/max(np.max(abs(v+u))for v in x for u in [0,*noise.values()]))
   cp=[np.rint(v*gain).astype(np.int16)for v in x]
   clean_exact=old_mode and all(np.array_equal(a,b)for a,b in zip(cp,a))
   for cond,u in [('clean',0),*noise.items()]:
    yp=[np.rint((v+u)*gain).astype(np.int16)for v in x]
    assert all(np.max(np.abs(v.astype(int)))<32767 for v in yp)
    m=None if cond=='clean'else metrics(cp,yp,span,sl)
    if cond in ('white5','protected_m5','protected0'):assert abs(m['broad_db']-5)<.03
    if cond in ('protected0','white_match0'):assert abs(m['high_body_db'])<.15
    if cond=='protected_m5':assert abs(m['high_body_db']+5)<.15
    for i,r in enumerate((r0,r1)):
     name=('train'if old_mode else'held')+':'+s+':'+r['key']+':'+cond;out[name]=yp[i]
     rows.append(dict(r,key=name,split=s,condition=cond,pair=pair,arm='original',body_interval=span[i],physical_release=N,gain=gain,train_original_clean=r['key']if old_mode else None,old_clean_exact=clean_exact,pcm_sha=H(yp[i]),noise_sha=None if cond=='clean'else H(u),pair_metrics=m))
    if m is not None:pairs.append(dict(split=s,pair=pair,condition=cond,gain=gain,old_clean_exact=clean_exact,**m,ratio=ratios.get(cond)))
 raw={};h=collections.defaultdict(dict)
 for root in ('piper','kitten'):
  d=J(P/(root+'-renders.json'));a=np.load(P/(root+'-renders.npz'));assert sha(P/(root+'-renders.npz'))==d['archive_sha']
  for r in d['rows']:
   x=a[r['key']];assert H(x)==r['sha'];raw[r['key']]=x;h[r['family'],r['source'],r['carrier']][r['role']]=r
 make(g,True);make(h,False)
 assert len(rows)==400 and len(pairs)==144
 np.savez_compressed(P/'audio.npz',**out);(P/'board.json').write_text(json.dumps(dict(rows=rows,pairs=pairs,archive_sha=sha(P/'audio.npz'),scope='80 prior synthetic TRAIN origins clean/white5/protected0, 32 fresh held clean/white5/protected_m5/protected0/white_match0. Same paired Gaussian w and common gain; joint active broadband5 dB and mean two role-specific Hann body high-band power control. No observer filtering or clipping.'),indent=2)+'\n')
 print('conditions',len(rows),'duration_s',sum(len(x)for x in out.values())/16000,'train clean exact',sum(r['old_clean_exact']for r in rows if r['condition']=='clean'and r['split']in ('HH','TH')))
 outg=collections.defaultdict(list)
 for r in pairs:outg[r['split']+'|'+r['condition']].append(r)
 agg={k:dict(pairs=len(v),broad_median=float(np.median([r['broad_db']for r in v])),broad_range=[min(r['broad_db']for r in v),max(r['broad_db']for r in v)],high_body_median=float(np.median([r['high_body_db']for r in v])),high_body_range=[min(r['high_body_db']for r in v),max(r['high_body_db']for r in v)],role_high_range=[min(a for r in v for a in r['role_high_db']),max(a for r in v for a in r['role_high_db'])],gain_min=min(r['gain']for r in v))for k,v in outg.items()}
 (P/'noise-aggregate.json').write_text(json.dumps(dict(scope='Measured postquantization pair SNR: active broadband RMS / Hann body mean highband power. Joint does not imply equal role or critical-phone SNR. Protected mixes offline oracle stimuli, not denoiser or real scene.',metrics=agg),indent=2)+'\n');print(agg)
if __name__=='__main__':main()
