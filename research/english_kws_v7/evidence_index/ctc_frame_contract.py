"""CTC reachability and deterministic frame pooling diagnostics."""
from __future__ import annotations
def minimum_ctc_frames(labels):
    """Each adjacent equal nonblank label requires a separating blank."""
    labels=list(labels)
    if any(isinstance(x,bool) or not isinstance(x,int) or x<=0 for x in labels):
        raise ValueError("nonblank positive integer labels required")
    return len(labels)+sum(a==b for a,b in zip(labels,labels[1:]))

def pair_mean_frames(x):
    """Reduce time by two, retaining the last odd frame exactly.

    This is a deterministic diagnostic control, not causal device alignment.
    """
    import numpy as np
    a=np.asarray(x)
    if a.ndim!=2 or len(a)==0 or not np.issubdtype(a.dtype,np.floating) or not np.isfinite(a).all():
        raise ValueError("nonempty finite floating frame matrix required")
    out=a[::2].copy()
    out[:len(a)//2]=(a[0:2*(len(a)//2):2]+a[1::2])*.5
    if not np.isfinite(out).all():raise ValueError("nonfinite pooled frames")
    return out
