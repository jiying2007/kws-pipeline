"""Deterministic PCM16 gain augmentation with explicit no-clipping contract."""
import numpy as np
def attenuate_pcm16(pcm,gain):
    x=np.asarray(pcm)
    if x.dtype!=np.int16 or x.ndim!=1 or not np.isfinite(gain) or not 0<gain<=1:raise ValueError('invalid PCM16 or attenuation')
    return np.rint(x.astype(np.float64)*gain).astype(np.int16)
def rotated_gains(gains,step):
    g=tuple(float(x) for x in gains)
    if not g or type(step)!=int or step<0 or not np.isfinite(g).all() or any(not 0<x<=1 for x in g):raise ValueError('invalid schedule')
    p=step%len(g)
    return g[p:]+g[:p]
