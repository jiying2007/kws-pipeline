"""Native duration-to-PCM coordinate contract."""
import numpy as np

def map_spans(durations,groups,hop,up,down,native_samples,render_samples):
 d=np.asarray(durations)
 if d.ndim!=1 or not np.isfinite(d).all() or (d<0).any() or not np.equal(d,np.rint(d)).all():raise ValueError('invalid native durations')
 if hop<=0 or up<=0 or down<=0 or int(d.sum())*hop!=native_samples:raise ValueError('duration/audio length mismatch')
 if render_samples!=(native_samples*up+down-1)//down:raise ValueError('resampled length mismatch')
 cut=np.concatenate(([0],np.cumsum(d,dtype=np.int64)*hop));spans=[]
 for start,end in groups:
  if not 0<=start<end<=len(d):raise ValueError('bad group')
  a,b=int(cut[start]),int(cut[end]);u=(a*up+down//2)//down;v=(b*up+down//2)//down
  if not 0<=u<=v<=render_samples:raise ValueError('out of range')
  spans.append([u,v])
 return spans
