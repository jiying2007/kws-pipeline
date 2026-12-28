"""Bounded exact phone-vs-blank evidence inside a query path.
Boundary states use blank-vs-nonblank log odds. Shift invariant; gradients
are w.r.t. acoustic logits (or normalized log posterior equivalently).
"""
import numpy as np

def anchored_phone_scores(logits,tokens,scale=3.):
    z=np.asarray(logits,float);ids=np.asarray(tokens)
    if z.ndim!=2 or z.shape[1]<2 or not len(z)or not np.isfinite(z).all()or ids.ndim!=1 or not len(ids)or not np.issubdtype(ids.dtype,np.integer)or np.any(ids<0)or np.any(ids>=z.shape[1])or not np.isfinite(scale)or scale<=0:raise ValueError('invalid anchor')
    n=z[:,1:];m=n.max(1);lse=m+np.log(np.exp(n-m[:,None]).sum(1));probs=np.exp(n-lse[:,None])
    d=z[:,ids]-z[:,0,None];mask=ids==0;d[:,mask]=(z[:,0]-lse)[:,None]
    t=np.tanh(d/scale)
    return scale*t,(ids,t,probs,z.shape[1])

def anchor_backward(gradient,cache):
    ids,t,p,C=cache;g=np.asarray(gradient,float)
    if g.shape!=t.shape or not np.isfinite(g).all():raise ValueError('invalid anchor gradient')
    d=g*(1-t*t);out=np.zeros((len(d),C))
    for j,k in enumerate(ids):
        if k:
            out[:,k]+=d[:,j];out[:,0]-=d[:,j]
        else:
            out[:,0]+=d[:,j];out[:,1:]-=d[:,j,None]*p
    return out
