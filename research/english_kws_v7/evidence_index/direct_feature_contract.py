"""Direct phonological probability-group and paired-control diagnostics.
No claim of joint phonological probability or truth.
"""
import numpy as np
import collections
from ctc_path_contrast import exact_states
def anchor(lp,paths):
 a,b=map(tuple,paths)
 i=next((i for i,(x,y)in enumerate(zip(a,b))if x!=y),None)
 if i is None:raise ValueError('contrast mismatch')
 deleted=len(a)==len(b)+1 and a[:i]+a[i+1:]==b
 replaced=len(a)==len(b) and a[i+1:]==b[i+1:]
 if not(deleted or replaced) or i+1>=len(a) or (not deleted and i+1>=len(b)):raise ValueError('contrast must precede shared suffix')
 coords=[]
 for seq,j in ((a,i+1),(b,i if deleted else i+1)):
  ll,occ=exact_states(lp,seq)
  if occ is None:return None
  v=occ[:,2*j+1];coords.append((ll,int(np.searchsorted(np.cumsum(v)/v.sum(),.5))))
 return dict(center=coords[int(coords[1][0]>coords[0][0])][1],spread=abs(coords[0][1]-coords[1][1]),margin=coords[0][0]-coords[1][0])
def peak2(x):
 x=np.asarray(x)
 if x.ndim!=1 or len(x)<2 or not np.isfinite(x).all():raise ValueError('incomplete feature support')
 return float(np.max((x[:-1]+x[1:])*.5))
def score(a,lp,center,contrast,ids):
 # 200 ms immediately before (and including) following shared phone center.
 lo=max(0,center-10);hi=center+1
 if hi>len(a) or hi>len(lp) or hi-lo<2:raise ValueError('invalid anchor')
 q=a[lo:hi];
 if q.ndim!=2 or q.shape[1]!=22 or not np.isfinite(q).all() or np.any((q<0)|(q>1)) or any(np.max(abs(q[:,l:h].sum(1)-1))>1e-5 for l,h in ((0,9),(9,12),(12,15),(15,20),(20,22))):raise ValueError('invalid direct groups')
 p=np.exp(lp[lo:hi]-np.logaddexp.reduce(lp[lo:hi],axis=1,keepdims=True))
 if contrast=='VD':
  # Product of group probabilities is a score, not a probability of articulator truth.
  direct=peak2(q[:,4]*q[:,15]*q[:,21]);baseline=peak2(p[:,ids['V']])
  detail=[peak2(q[:,4]),peak2(q[:,15]),peak2(q[:,21])]
 elif contrast=='MR':
  direct=peak2(q[:,3])-peak2(q[:,2]*q[:,15]);baseline=peak2(p[:,ids['R']])-peak2(p[:,ids['M']])
  detail=[peak2(q[:,3]),peak2(q[:,2]*q[:,15])]
 else:raise ValueError('unknown contrast')
 return dict(direct=direct,baseline=baseline,details=detail)
def threshold(p,n):
 if not p or not n:raise ValueError('both classes required')
 x=sorted(set(p+n));t=[float(np.nextafter(x[0],-np.inf))]+[(a+b)/2 for a,b in zip(x,x[1:])]+[float(np.nextafter(x[-1],np.inf))]
 # equal class weight, with conservative higher threshold tie-break.
 return max(t,key=lambda v:(sum(s>=v for s in p)/len(p)+sum(s<v for s in n)/len(n),v))
def summarize(rows,thresholds):
 out={}
 for contrast in ('MR','VD'):
  R=[r for r in rows if r['contrast']==contrast];good=[r for r in R if r['scorable']]
  d={'rows':len(R),'scorable':len(good),'support':sum(r['conditional'] for r in R)}
  for model in ('direct','baseline'):
   for view in ('full','prefix'):
    k=model+'|'+view;t=thresholds[contrast][k];pos=[r for r in good if r['role']%2==0];neg=[r for r in good if r['role']%2==1]
    # paired within source, group and prefix-presence; missing pair retained as denominator.
    pairs=collections.defaultdict(dict)
    for r in good:pairs[(r['source'],r['group'],r['role']//2)][r['role']%2]=r[view][model]
    d[k]=dict(pos=[sum(r[view][model]>=t for r in pos),sum(r['role']%2==0 for r in R)],false=[sum(r[view][model]>=t for r in neg),sum(r['role']%2==1 for r in R)],unknown=len(R)-len(good),paired=[sum(z.get(0,-np.inf)>z.get(1,np.inf) for z in pairs.values()),len(R)//2],conditional_pos=[sum(r[view][model]>=t for r in pos if r['conditional']),sum(r['role']%2==0 and r['conditional'] for r in R)],conditional_false=[sum(r[view][model]>=t for r in neg if r['conditional']),sum(r['role']%2==1 and r['conditional'] for r in R)])
  out[contrast]=d
 return out
