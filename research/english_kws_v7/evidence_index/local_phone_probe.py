"""Training-only normalized ridge probe; explicit oracle-localized diagnostic."""
import numpy as np

def fit_pair_ridge(features,labels,l2=1.):
    x=np.asarray(features,dtype=float);t=np.asarray(labels,dtype=float)
    if (x.ndim!=2 or not x.shape[0] or not x.shape[1] or t.shape!=(len(x),)
        or not np.isfinite(x).all() or not np.isfinite(t).all()
        or set(t.tolist())!={-1.,1.} or not np.isfinite(l2) or l2<=0):
        raise ValueError('invalid binary ridge fit')
    mu=x.mean(0);sd=np.maximum(x.std(0),1e-6);z=(x-mu)/sd
    w=np.linalg.solve(z.T@z+l2*np.eye(z.shape[1]),z.T@t)
    return mu,sd,w,float(t.mean())

def pair_ridge_score(features,mu,sd,w,b):
    x=np.asarray(features,dtype=float);mu=np.asarray(mu,dtype=float);sd=np.asarray(sd,dtype=float);w=np.asarray(w,dtype=float)
    if (x.ndim not in (1,2) or mu.ndim!=1 or x.shape[-1]!=len(mu) or sd.shape!=mu.shape or w.shape!=mu.shape
        or not all(np.isfinite(v).all() for v in (x,mu,sd,w)) or np.any(sd<=0) or not np.isfinite(b)):
        raise ValueError('invalid fixed probe')
    return ((x-mu)/sd)@w+b
