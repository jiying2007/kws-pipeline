"""Training-only cross-source valid-frame feature statistic interpolation."""
from __future__ import annotations
import numpy as np

def mix_style(x, donor, weight=.5, floor=1e-4):
    """Interpolate per-channel valid-frame mean/std; retain x's frame count/order.

    Neither padded nor test frames belong in either tensor. Caller must verify
    text/label and source constraints. No waveform or label is generated.
    """
    x=np.asarray(x,dtype=np.float32);y=np.asarray(donor,dtype=np.float32)
    if x.ndim!=2 or y.ndim!=2 or min(x.shape+y.shape)<1 or x.shape[1]!=y.shape[1] or not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(weight) or not 0<=weight<=1 or not np.isfinite(floor) or floor<=0:
        raise ValueError("invalid instance statistics")
    if weight==0:return x.copy()
    mu=x.mean(0);sd=np.maximum(x.std(0),floor)
    my=y.mean(0);sy=np.maximum(y.std(0),floor)
    return np.ascontiguousarray((x-mu)/sd*((1-weight)*sd+weight*sy)+(1-weight)*mu+weight*my)
