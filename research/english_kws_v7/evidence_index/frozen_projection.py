"""Fit a frozen train-only orthogonal feature projection; no held or target fitting."""
import numpy as np
def fit_projection(train,width=128,variance_floor=.01):
    x=np.asarray(train,dtype=np.float64)
    if x.ndim!=2 or x.shape[0]<2 or not np.isfinite(x).all() or type(width) is not int or width<=0 or variance_floor<=0:raise ValueError('bad train features')
    mean=x.mean(0);z=x-mean
    cov=z.T@z/(len(z)-1);val,vec=np.linalg.eigh(cov);n=min(width,x.shape[1]);idx=np.argsort(val)[::-1][:n];val=np.maximum(val[idx],0);vec=vec[:,idx]
    # Sign-canonicalise eigenvectors for reproduction on one implementation.
    for i in range(n):
        if vec[np.argmax(abs(vec[:,i])),i]<0:vec[:,i]*=-1
    floor=max(float(val[0])*variance_floor,1e-10)
    W=vec/np.sqrt(np.maximum(val,floor))
    return mean,W,width
def apply_projection(x,mean,W,width):
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=2 or x.shape[1]!=len(mean) or W.shape[0]!=len(mean) or W.shape[1]>width or not np.isfinite(x).all():raise ValueError('bad features')
    y=(x-mean)@W
    return np.pad(y,((0,0),(0,width-y.shape[1]))).astype(np.float32)
