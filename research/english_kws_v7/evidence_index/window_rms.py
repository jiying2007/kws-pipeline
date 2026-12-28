"""Unit RMS over each already-completed window, never over unseen suffix."""
import numpy as np
def window_unit_rms(x):
    a=np.asarray(x,dtype=np.float32)
    if a.ndim!=2 or a.shape[1]==0 or not np.isfinite(a).all():raise ValueError('bad window')
    r=np.sqrt(np.mean(a*a,axis=1,keepdims=True))
    return a/np.where(r>0,r,1)
