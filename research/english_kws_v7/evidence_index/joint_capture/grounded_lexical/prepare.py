import json,hashlib,collections
from pathlib import Path
import numpy as np
from scipy.signal import lfilter
from masking import plan_pair,attenuate
P=Path(__file__).resolve().parent;J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
groups=collections.defaultdict(dict);clean={}
for root in ('piper','kitten'):
 d=J(P/(root+'-renders.json'));z=np.load(P/(root+'-renders.npz'));assert sha(P/(root+'-renders.npz'))==d['archive_sha']
 for r in d['rows']:
  a=z[r['key']];assert H(a)==r['sha'];clean[r['key']]=a;g=groups[r['family'],r['root'],r['source'],r['carrier']];assert r['role']not in g;g[r['role']]=r
rows=[];out={};maskplan=[];pairs=[]
for i,(k,g)in enumerate(sorted(groups.items())):
 assert set(g)=={0,1};r0,r1=g[0],g[1];n=max(r['samples']for r in g.values());N=n+6400
 x=[np.pad(clean[r['key']].astype(float),(3200,N-3200-r['samples']))for r in (r0,r1)]
 spans=[[3200+a for a in r['body_span']]for r in (r0,r1)];plan=plan_pair(spans,N)
 selected=r0['selected_for_mask'];assert selected==r1['selected_for_mask']
 arms={'original':x}
 if selected:
  maskplan.append(dict(pair=i,root=r0['root'],family=r0['family'],source=r0['source'],carrier=r0['carrier'],spans=spans,**plan))
  if plan['sham']is not None:
   arms['body_absent']=[attenuate(a,plan['body'])for a in x];arms['carrier_sham']=[attenuate(a,plan['sham'])for a in x]
   for a,b in spans:assert a>=plan['body'][0]+160 and b<=plan['body'][1]-160
 rng=np.random.default_rng(np.random.SeedSequence([1320001,i]));w=rng.normal(size=N);low=lfilter([1],[1,-.91],w);u=.74*low+.26*w;sl=slice(3200,3200+n);joint_rms=np.sqrt(np.mean(np.stack(x)[:,sl]**2));u=u/np.sqrt(np.mean(u[sl]**2))*joint_rms*10**(-5/20)
 maxpeak=max(float(np.max(abs(a+noise)))for v in arms.values()for a in v for noise in (0,u));gain=min(1.,.98*32767/maxpeak)
 pairs.append(dict(pair=i,group=list(k),duration=N,mask_geometry=plan,selected=selected,actual_mask=selected and plan['sham']is not None,noise_sha=H(u),joint_snr=20*np.log10(joint_rms/np.sqrt(np.mean(u[sl]**2))),gain=gain))
 for arm,signals in arms.items():
  for r,a,orig in zip((r0,r1),signals,x):
   for cond,noise in [('clean',0),('5dB',u)]:
    y=np.rint((a+noise)*gain).astype(np.int16);key=r['key']+'|'+arm+'|'+cond;out[key]=y
    rows.append(dict(r,key=key,pair=i,condition=cond,arm=arm,physical_release=N,body_interval=spans[r['role']],common_body_mask=plan['body'],common_sham_mask=plan['sham'],noise_sha=H(u),gain=gain,pcm_sha=H(y),removed_energy=float(np.sum((orig-a)**2)),reference_energy=float(np.sum(orig**2)),per_role_snr=20*np.log10(np.sqrt(np.mean(orig[sl]**2))/np.sqrt(np.mean(u[sl]**2)))if cond=='5dB'else None))
np.savez_compressed(P/'audio.npz',**out);(P/'board.json').write_text(json.dumps(dict(rows=rows,pairs=pairs,maskplan=maskplan,archive_sha=sha(P/'audio.npz'),scope='Common physical prefix/suffix padding and same noise/gain per pair and all arms. 5dB joint original active-window RMS, role SNR may vary. Shared union mask with 40ms guard, 10ms raised-cosine; same-length preceding carrier mask with 10ms gap. Missing geometry stays original, no observer filtering.'),indent=2)+'\n')
print('origins',len(clean),'actual rows',len(rows),'selected pairs',len(maskplan),'mask pairs',sum(a['reason']=='OK'for a in maskplan),'clipped',sum((abs(a.astype(int))>=32767).sum()for a in out.values()))
