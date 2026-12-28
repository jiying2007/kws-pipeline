"""Exact-path cosine gradient for both causal encoded sequences and shared projection."""
import numpy as np
from aligned_audio_metric import minimum_path, _normalized

def aligned_inputs_gradient(a,b,W,path=None):
    a,b,W=np.asarray(a,float),np.asarray(b,float),np.asarray(W,float)
    if a.ndim!=2 or b.ndim!=2 or W.ndim!=2 or a.shape[1]!=W.shape[0] or b.shape[1]!=W.shape[0] or not len(a)or not len(b):raise ValueError('bad embeddings')
    x,nx=_normalized(a@W);y,ny=_normalized(b@W)
    c=np.clip(1-x@y.T,0,2);p=minimum_path(c)if path is None else np.asarray(path)
    if p.ndim!=2 or p.shape[1]!=2 or not len(p)or not np.issubdtype(p.dtype,np.integer)or np.any(p<0)or np.any(p[:,0]>=len(x))or np.any(p[:,1]>=len(y)):raise ValueError('bad path')
    i,j=p.T;gx=np.zeros_like(x);gy=np.zeros_like(y);sim=np.sum(x[i]*y[j],axis=1,keepdims=True)
    np.add.at(gx,i,-(y[j]-sim*x[i])/nx[i]/len(p));np.add.at(gy,j,-(x[i]-sim*y[j])/ny[j]/len(p))
    return float(c[i,j].mean()),gx@W.T,gy@W.T,a.T@gx+b.T@gy,p

def paired_margin_loss(positive,negative,margin=.05,temperature=8.):
    """Logistic loss for positive score minus hardest-negative score. Scores
    are same continuous metric units; no inference threshold adjusted."""
    if not np.isfinite([positive,negative,margin,temperature]).all()or margin<0 or temperature<=0:raise ValueError('invalid margin')
    z=temperature*(margin-positive+negative)
    g=temperature*np.exp(-np.logaddexp(0,-z))
    return float(np.logaddexp(0,z)),float(-g),float(g)
