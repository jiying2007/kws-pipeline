"""Frozen training-only PCA whitening used for equal-dimensional representation probes."""
import numpy as np

def fit_projection(rows,rank=256,variance_floor=1e-6):
    x=np.asarray(rows,dtype=np.float64)
    if x.ndim!=2 or len(x)<2 or not np.isfinite(x).all() or not isinstance(rank,int) or not 1<=rank<=min(x.shape) or not np.isfinite(variance_floor) or variance_floor<=0:
        raise ValueError('invalid projection fit')
    mu=x.mean(0);z=x-mu
    d,v=np.linalg.eigh(z.T@z/(len(x)-1));order=np.argsort(d)[::-1][:rank];d=d[order];v=v[:,order]
    # Fixed signs avoid sign ambiguity; repeated eigenspaces may still vary by LAPACK.
    sign=np.sign(v[np.argmax(np.abs(v),axis=0),np.arange(rank)]);v*=np.where(sign==0,1,sign)
    w=v/np.sqrt(np.maximum(d,variance_floor))[None,:]
    return mu.astype(np.float32),w.astype(np.float32),d.astype(np.float64)

def project(x,mu,w):
    a=np.asarray(x,dtype=np.float32);mu=np.asarray(mu,dtype=np.float32);w=np.asarray(w,dtype=np.float32)
    if a.ndim!=2 or mu.shape!=(a.shape[1],)or w.ndim!=2 or w.shape[0]!=a.shape[1]or not all(np.isfinite(q).all()for q in (a,mu,w)):
        raise ValueError('invalid frozen projection')
    return np.ascontiguousarray((a-mu)@w,np.float32)
