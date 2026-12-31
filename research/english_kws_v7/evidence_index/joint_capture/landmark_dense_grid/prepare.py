import json,hashlib
from pathlib import Path
import numpy as np
from scipy.signal import lfilter
from cues import features,anchors,WINDOW
P=Path(__file__).resolve().parent;J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
rows=[];out={};feat={}
for root,offset in [('kitten',-740),('piper',-412)]:
 d=J(P/(root+'-renders.json'));Z=np.load(P/(root+'-renders.npz'));assert sha(P/(root+'-renders.npz'))==d['archive_sha']
 for r in d['rows']:
  x=Z[r['origin']];assert H(x)==r['sha'];p=np.pad(x.astype(float),(3200,3200));p=p[:len(p)//320*320]
  # Independent of role, same noise seed and waveform prefix for a pair, same exact residual scaled within a clip.
  rng=np.random.default_rng(np.random.SeedSequence([1318001,r['family'],r['carrier'],sum(ord(c)*i for i,c in enumerate(r['source'],1))]));w=rng.normal(size=len(p)+320);low=lfilter([1],[1,-.91],w);u=(.74*low+.26*w)[:len(p)];u=u/np.sqrt(np.mean(u[3200:3200+len(x)]**2))*np.sqrt(np.mean(x.astype(float)**2));u=u[:len(p)]
  # Gain common over all SNR arms, preserving amplitude relation.
  gain=min(1.,.98*32767/max(np.max(abs(p)),np.max(abs(p+10**(-5/20)*u)),np.max(abs(p+10**(-10/20)*u))))
  span=[3200+int(a)+offset for a in r['critical_span']];mid=sum(span)//2
  cue=anchors(p*gain/32768.,mid)
  pos,fc=features(p*gain/32768.);crms=np.array([np.sqrt(np.mean((p[e-WINDOW:e]*gain/32768.)**2))for e in pos],np.float32)
  for cond,snr in [('clean',None),('10dB',10),('5dB',5)]:
   a=np.rint((p if snr is None else p+10**(-snr/20)*u)*gain).astype(np.int16);k=r['origin']+'|'+cond;out[k]=a
   t,F=features(a.astype(float)/32768.);assert np.array_equal(pos,t);feat[k]=F;feat[k+'|release']=t;feat[k+'|clean_rms']=crms
   rows.append(dict(r,key=k,root=root,condition=cond,span=span,cue=cue,pcm_sha=H(a),features_sha=H(F),release_sha=H(t),noise_sha=H(u),gain=gain))
np.savez_compressed(P/'full.npz',**out);np.savez_compressed(P/'features.npz',**feat)
(P/'board.json').write_text(json.dumps(dict(rows=rows,full_sha=sha(P/'full.npz'),features_sha=sha(P/'features.npz'),scope='No fit on CAL/CHECK. True V/B interval is proxy, generated mark corrected from V1316; waveform cue proposals use clean only, no teacher truth.'),indent=2)+'\n')
print('rows',len(rows),'windows',sum(len(feat[r['key']])for r in rows),'clipped',sum((abs(a.astype(int))>=32767).sum()for a in out.values()))
