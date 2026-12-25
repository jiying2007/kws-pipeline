"""Affine, task-supervised factorized, and nonlinear frozen-feature readouts.

The factorized affine head may learn supervised discriminative directions
discarded by unsupervised PCA. No frozen speech encoder, assets or data.
"""
import numpy as np
from numpy_native_trainability import logsoftmax

def readout_forward(x, params, nonlinear=False):
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=2 or not np.isfinite(x).all():raise ValueError('invalid features')
    p={k:np.asarray(v,dtype=np.float64)for k,v in params.items()}
    if set(p)=={'W','c'}:h=x
    elif set(p)=={'A','b','W','c'}:
        if p['A'].ndim!=2 or p['A'].shape[0]!=x.shape[1] or p['b'].shape!=(p['A'].shape[1],):raise ValueError('invalid bottleneck')
        h=x@p['A']+p['b']
        if nonlinear:h=np.tanh(h)
    else:raise ValueError('bad readout keys')
    if p['W'].ndim!=2 or p['W'].shape[0]!=h.shape[1]or p['c'].shape!=(p['W'].shape[1],)or any(not np.isfinite(v).all()for v in p.values()):raise ValueError('bad readout state')
    return logsoftmax(h@p['W']+p['c']),h

def readout_backward(x,h,d,params,nonlinear=False):
    """d is gradient w.r.t. pre-softmax logits, not log-posterior."""
    x=np.asarray(x,dtype=np.float64);h=np.asarray(h,dtype=np.float64);d=np.asarray(d,dtype=np.float64)
    if x.ndim!=2 or h.ndim!=2 or d.ndim!=2 or not len(x)==len(h)==len(d):raise ValueError('bad gradient dimensions')
    p=params
    g={'W':h.T@d,'c':d.sum(0)}
    if 'A' in p:
        z=d@p['W'].T
        if nonlinear:z*=1-h*h
        g.update(A=x.T@z,b=z.sum(0))
    return g
