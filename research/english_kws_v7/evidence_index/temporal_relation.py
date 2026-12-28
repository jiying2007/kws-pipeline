"""Research-only symmetric posterior Gram auxiliary with explicit phone anchor.
Each input row is normalized probability geometry; no claim of causal teacher.
"""
import numpy as np

def posterior_relation(logp,teacher_logp):
    """Mean squared strict lower-triangle Gram residual and logit gradient.
    Symmetry makes lower and upper equivalent; diagonal excluded. Feature
    geometry alone cannot preserve named phone identity. CTC must anchor labels.
    """
    a=np.asarray(logp,dtype=np.float64);b=np.asarray(teacher_logp,dtype=np.float64)
    if a.ndim!=2 or b.ndim!=2 or len(a)!=len(b) or len(a)<2 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('expected same valid clock and finite posteriors')
    p=np.exp(a);q=np.exp(b)
    if not np.allclose(p.sum(1),1,rtol=0,atol=1e-5) or not np.allclose(q.sum(1),1,rtol=0,atol=1e-5):
        raise ValueError('expected normalized log posterior')
    n=np.linalg.norm(p,axis=1,keepdims=True);u=p/n
    v=q/np.linalg.norm(q,axis=1,keepdims=True)
    r=u@u.T-v@v.T
    np.fill_diagonal(r,0)
    denom=len(p)*(len(p)-1)
    loss=float(np.sum(r*r)/denom)
    du=(4/denom)*(r@u)
    dp=(du-u*(du*u).sum(1,keepdims=True))/n
    dz=p*(dp-(dp*p).sum(1,keepdims=True))
    return loss,dz

def marginal_ctc(logp,paths,reference_length=None):
    """Uniform prior over *distinct* reachable reference paths.
    Normalize by a fixed reference length, not by selected best path.
    Returns loss and exact mixture gradient w.r.t. logits.
    """
    from numpy_native_trainability import ctc_loss_gradient
    if not paths:raise ValueError('missing paths')
    labels=sorted(set(tuple(int(k) for k in p) for p in paths))
    if len(labels)!=len(paths):raise ValueError('duplicate path')
    n=min(len(p) for p in labels) if reference_length is None else reference_length
    if not isinstance(n,int) or n<1:raise ValueError('bad reference length')
    v=[ctc_loss_gradient(logp,p) for p in labels]
    l=np.array([a[0] for a in v]);z=-l
    norm=np.logaddexp.reduce(z)
    w=np.exp(z-norm)
    return float((-norm+np.log(len(labels)))/n),sum(float(a)*g for a,(_,g) in zip(w,v))/n

def conditional_ctc_posterior(logp,paths):
    """Teacher per-frame class occupancy conditional on declared CTC paths.
    It is a label-constrained weak alignment, not independent acoustic truth.
    """
    p=np.asarray(logp,dtype=np.float64)
    _,g=marginal_ctc(p,paths,reference_length=1)
    q=np.exp(p)-g
    if np.min(q)<-1e-9 or not np.allclose(q.sum(1),1,rtol=0,atol=1e-8):
        raise ValueError('invalid conditional occupancy')
    q=np.maximum(q,0)
    return q/q.sum(1,keepdims=True)
