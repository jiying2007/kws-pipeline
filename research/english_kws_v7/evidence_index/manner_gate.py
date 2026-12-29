"""Respect PhonoQ conditional place/voice validity before computing a two-frame /V/ proxy."""
import numpy as np
def gated_v_peak(groups,center,lookback=10):
 a=np.asarray(groups)
 if a.ndim!=2 or a.shape[1]!=22 or not np.isfinite(a).all() or np.any((a<0)|(a>1)) or type(center)is not int or center<1 or center>=len(a):raise ValueError('invalid groups or anchor')
 if any(np.max(abs(a[:,l:h].sum(1)-1))>1e-5 for l,h in ((0,9),(9,12),(12,15),(15,20),(20,22))):raise ValueError('invalid group sums')
 lo=max(0,center-lookback);q=a[lo:center+1];m=q[:,:9].argmax(1)==4
 v=q[:,4]*q[:,15]*q[:,21];p=(v[:-1]+v[1:])*.5;valid=m[:-1]&m[1:]
 return float(p[valid].max())if valid.any()else 0.
