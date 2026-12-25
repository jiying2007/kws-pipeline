"""Positive source × family matrix balancing for matched ordinary research.

Scores must be chosen on training-only cells; balancing both margins controls
source and lexical exposure, not phonetic truth. Each pair's two labels get
equal weight. No held results or model promotion are used here.
"""
import numpy as np

def balance_pair_weights(scores,tol=1e-10,max_iter=10000):
    a=np.asarray(scores,dtype=float)
    if a.ndim!=2 or min(a.shape)<1 or not np.isfinite(a).all()or np.any(a<=0)or not np.isfinite(tol)or tol<=0 or not isinstance(max_iter,int)or max_iter<1:raise ValueError('invalid positive score matrix')
    # One unit of weight per existing pair cell on average.
    a=a/a.max()
    R,C=a.shape
    for _ in range(max_iter):
        a*=C/a.sum(1,keepdims=True)
        a*=R/a.sum(0,keepdims=True)
        if max(float(np.max(np.abs(a.sum(1)-C))),float(np.max(np.abs(a.sum(0)-R))))<=tol:
            return a
    raise ValueError('pair balance failed to converge')
