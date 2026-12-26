"""Differentiable causal acoustic/query interaction; static ordered query blocks.
Projection and query embeddings may be fixed while acoustic encoder is trained.
No future frame used. This is not an exact phoneme aligner.
"""
import numpy as np

def condition(hidden,projection,bias,query_blocks):
    h=np.asarray(hidden,float);a=np.asarray(projection,float);b=np.asarray(bias,float);q=np.asarray(query_blocks,float)
    if h.ndim!=2 or a.ndim!=2 or h.shape[1]!=a.shape[0] or b.shape!=(a.shape[1],)or q.ndim!=2 or q.shape[1]!=a.shape[1] or not all(np.isfinite(x).all()for x in(h,a,b,q)):
        raise ValueError('invalid conditioning inputs')
    z=np.tanh(h@a+b)
    return np.concatenate([h]+[z*v for v in q],axis=1),(z,a,q,h.shape[1])

def condition_backward(gradient,cache):
    z,a,q,n=cache;g=np.asarray(gradient,float)
    if g.shape!=(len(z),n+q.size)or not np.isfinite(g).all():raise ValueError('invalid conditioning gradient')
    dz=(g[:,n:].reshape(len(z),len(q),q.shape[1])*q[None]).sum(1)
    return g[:,:n]+(dz*(1-z*z))@a.T
