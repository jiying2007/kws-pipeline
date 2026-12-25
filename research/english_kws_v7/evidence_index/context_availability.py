"""Diagnostic utilities for suffix interventions and bounded-prefix inference.

All boundaries are in input samples, with cuts exclusive. Perturbations are
not labels. No assertion about a neural model's receptive field is inferred
solely from the timestamp attached to its output.
"""
import numpy as np

def suffix_reverse(pcm, cut):
    x=np.asarray(pcm)
    if x.ndim!=1 or not np.issubdtype(x.dtype,np.signedinteger) or not 0<cut<len(x)-1:
        raise ValueError("invalid mono PCM or cut")
    y=x.copy();y[cut:]=y[cut:][::-1]
    return y

def prefix_blocks(n_samples, n_ticks, block=2, horizon=0, hop=640, local_end=880):
    """Block last tick's local window end + explicit future ticks; no fabricated padding."""
    if min(n_samples,n_ticks,block,hop,local_end)<=0 or horizon<0:
        raise ValueError("invalid prefix clock")
    return [(a,min(a+block,n_ticks),min(n_samples,(min(a+block,n_ticks)-1+horizon)*hop+local_end))
            for a in range(0,n_ticks,block)]

def safe_before_cut(centers, cut, right_support):
    c=np.asarray(centers,dtype=float)
    if c.ndim!=1 or not np.isfinite(c).all() or cut<=0 or right_support<0:
        raise ValueError("invalid support")
    return c+right_support<cut

def paired_change(a,b,mask):
    a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float);m=np.asarray(mask,dtype=bool)
    if a.shape!=b.shape or a.ndim!=2 or m.shape!=(len(a),) or not m.any() or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("invalid aligned pair")
    x=a[m];y=b[m];d=x-y
    cos=np.sum(x*y,1)/np.maximum(np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1),1e-12)
    return dict(frames=int(len(x)),rmse=float(np.sqrt(np.mean(d*d))),max_abs=float(np.max(abs(d))),mean_cosine=float(np.mean(cos)))
