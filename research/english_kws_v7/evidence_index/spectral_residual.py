"""Preserve existing 4x40 causal stack; add current two-frame within-pair detail."""
import numpy as np

def augment(mel,old_features,current_sd):
    m=np.asarray(mel);a=np.asarray(old_features);s=np.asarray(current_sd)
    if m.ndim!=2 or m.shape[1]!=80 or a.shape!=(len(m)//2,160) or s.shape!=(80,) or not np.isfinite(m).all()or not np.isfinite(a).all()or not np.isfinite(s).all()or np.any(s<=0):raise ValueError('invalid spectral stack')
    n=len(a);v=m[:2*n].reshape(n,2,40,2);res=.5*(v[:,:,:,1]-v[:,:,:,0]);return np.concatenate([a,res.reshape(n,80)/s],axis=1)

def warm_expand(weight):
    w=np.asarray(weight)
    if w.ndim!=3 or w.shape[1:]!=(160,3)or not np.isfinite(w).all():raise ValueError('expected old causal kernel')
    return np.pad(w,((0,0),(0,80),(0,0)))
