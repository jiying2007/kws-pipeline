"""Centered-log-posterior ridge probe, with an unpenalized intercept."""
import numpy as np

def fit(x,lp,penalty=.001):
    a=np.asarray(x,dtype=np.float64);b=np.asarray(lp,dtype=np.float64)
    if a.ndim!=2 or b.ndim!=2 or len(a)!=len(b)or not len(a)or a.shape[1]<1 or b.shape[1]<2 or not np.isfinite(a).all()or not np.isfinite(b).all()or not np.isfinite(penalty)or penalty<=0:
        raise ValueError('invalid ridge fit')
    # Remove common logit offset, preserving the normalized distribution.
    b=b-b.mean(1,keepdims=True);m=a.mean(0);n=b.mean(0);z=a-m
    w=np.linalg.solve(z.T@z+len(a)*penalty*np.eye(a.shape[1]),z.T@(b-n))
    bias=n-m@w
    return w.astype(np.float32),bias.astype(np.float32)
def infer(x,w,b):
    a=np.asarray(x,dtype=np.float32);w=np.asarray(w,dtype=np.float32);b=np.asarray(b,dtype=np.float32)
    if a.ndim!=2 or w.ndim!=2 or a.shape[1]!=w.shape[0]or b.shape!=(w.shape[1],)or not all(np.isfinite(q).all()for q in (a,w,b)):
        raise ValueError('invalid ridge inference')
    z=a@w+b;z-=np.logaddexp.reduce(z,axis=1,keepdims=True)
    return np.ascontiguousarray(z,np.float32)
