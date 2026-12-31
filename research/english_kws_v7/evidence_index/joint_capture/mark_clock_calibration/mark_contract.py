"""Root-level mark calibration to independent clean observer anchors.
Only use development rows; inference is an offline corpus-label diagnostic.
"""
import numpy as np
def fit_offsets(rows):
 groups={}
 for r in rows:
  if r['part']!='dev' or not r['qualified'] or r['condition']!='clean':continue
  root=r['source'].split('-')[0];groups.setdefault(root,[]).append(int(r['peer'])-int(r['mid']))
 return {k:int(np.rint(np.median(v)))for k,v in groups.items()},{k:len(v)for k,v in groups.items()}
def paired_windows(x,mid,corrected,half=960):
 x=np.asarray(x,np.float32);release=max(mid,corrected)+half;lo=min(mid,corrected)-half
 if x.ndim!=1 or lo<0 or release>len(x):raise ValueError('invalid physical clock')
 rms=max(float(np.sqrt(np.mean(x[:release].astype(np.float64)**2))),1e-4)
 return tuple(x[c-half:c+half]/rms for c in (mid,corrected)),release
