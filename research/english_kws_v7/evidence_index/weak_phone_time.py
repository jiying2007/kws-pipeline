"""Weak soft phone-position weighting for training only.

A recorded publisher event is not a verified phoneme boundary. The
frame grid is an approximate feature-time center, never physical latency.
"""
import numpy as np

def gaussian_position_weights(centers, frames, *, origin=.0275, stride=.040, sigma=.060):
    c=np.asarray(centers,dtype=np.float64)
    if c.ndim!=1 or not len(c) or not np.isfinite(c).all() or np.any(np.diff(c)<=0) or not isinstance(frames,int) or isinstance(frames,bool) or frames<1:
        raise ValueError("strict ordered centers and positive frame count required")
    if not np.isfinite([origin,stride,sigma]).all() or stride<=0 or sigma<=0:raise ValueError("invalid frame grid")
    t=origin+stride*np.arange(frames,dtype=np.float64)
    z=-.5*((t[:,None]-c[None,:])/sigma)**2
    z-=z.max(0,keepdims=True)
    w=np.exp(z);w/=w.sum(0,keepdims=True)
    return w.astype(np.float32)

def uniform_endpoint_centers(centers):
    c=np.asarray(centers,dtype=np.float64)
    if c.ndim!=1 or not len(c) or not np.isfinite(c).all() or np.any(np.diff(c)<=0):raise ValueError("strict ordered centers required")
    return np.linspace(c[0],c[-1],len(c))
