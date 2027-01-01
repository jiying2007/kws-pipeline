"""Ordered slot pooling under a declared finite normalized placement prior.
Not a CTC probability; use identical geometry for reference and foil."""
import numpy as np
from scipy.special import logsumexp
def log_partition(scores,allowed,log_prior=None,min_gap=1,max_gap=None):
    x=np.asarray(scores,float);a=np.asarray(allowed,bool)
    if x.ndim!=2 or x.shape!=a.shape or not x.size or not np.isfinite(x).all() or min_gap<1 or (max_gap is not None and max_gap<min_gap):raise ValueError('contract')
    w=np.zeros_like(x) if log_prior is None else np.asarray(log_prior,float)
    if w.shape!=x.shape or not np.isfinite(w).all():raise ValueError('prior')
    e=np.where(a,x+w,-np.inf);d=e[0]
    for row in e[1:]:
        n=len(d);v=np.full(n,-np.inf)
        for j in range(min_gap,n):
            v[j]=logsumexp(d[max(0,j-max_gap)if max_gap is not None else 0:j-min_gap+1])
        d=row+v
    return float(logsumexp(d))
def normalized(scores,allowed,log_prior=None,min_gap=1,max_gap=None):
    x=np.asarray(scores,float)
    total=log_partition(np.zeros_like(x),allowed,log_prior,min_gap,max_gap)
    if not np.isfinite(total):return None,total
    return log_partition(x,allowed,log_prior,min_gap,max_gap)-total,total
def feasible(eligible):
    a=np.asarray(eligible,bool)
    if a.ndim!=2 or not a.shape[0]:raise ValueError('contract')
    start=0
    for row in a:
        k=np.flatnonzero(row[start:])
        if not len(k):return False
        start+=int(k[0])+1
    return True
