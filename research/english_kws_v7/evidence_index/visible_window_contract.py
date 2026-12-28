"""Physical visibility contract for a noncausal **within-window** verifier."""
import numpy as np
def visible_window(pcm,cut,lo,now,max_samples):
    a=np.asarray(pcm)
    if a.ndim!=1 or not all(isinstance(v,(int,np.integer)) for v in (cut,lo,now,max_samples))or not 0<=lo<cut<=min(now,len(a))or cut-lo>max_samples or max_samples<=0:raise ValueError("window not physically available")
    return np.ascontiguousarray(a[lo:cut])
def aligned_prefix_targets(features,teacher):
    a,b=np.asarray(features),np.asarray(teacher)
    if a.ndim!=2 or b.ndim!=2 or len(a)!=len(b)or not len(a)or not np.isfinite(a).all()or not np.isfinite(b).all():raise ValueError("different visible clocks")
    return len(a)
