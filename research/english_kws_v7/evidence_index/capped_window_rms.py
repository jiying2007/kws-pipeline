"""Bound RMS amplification while preserving quiet nonconstant windows.
Validity is only a constant-signal guard, not speech detection.
"""
import numpy as np
def capped_window_rms(windows,min_rms):
    x=np.asarray(windows,dtype=np.float32)
    if x.ndim!=2 or x.shape[1]==0 or not np.isfinite(x).all() or not np.isfinite(min_rms) or not 0<min_rms<=1:raise ValueError('invalid RMS contract')
    rms=np.sqrt(np.mean(x*x,axis=1))
    if not np.isfinite(rms).all():raise ValueError('RMS overflow')
    scale=np.maximum(rms,min_rms)
    valid=np.ptp(x,axis=1)>0
    out=x/scale[:,None]
    return out,rms,1/scale,valid
