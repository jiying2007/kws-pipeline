"""Probability-mass-preserving timing intervention for a distinct token group.

Research diagnostic only: no caller-supplied truth or forced boundary is assumed
by the transform. Use independently predicted weights in an actual candidate.
"""
import numpy as np

def gate_group(log_probs, group, weights, blank=0):
    """Attenuate group mass, transferring removed mass to blank.

    Keeps within-group odds and every other class unchanged. Weights are
    probabilities in (0, 1], one per time frame.
    """
    lp=np.asarray(log_probs,dtype=np.float64); w=np.asarray(weights,dtype=np.float64)
    ids=tuple(group)
    if (lp.ndim!=2 or not len(lp) or w.shape!=(len(lp),) or len(ids)<1
        or any(not isinstance(i,(int,np.integer)) or i==blank or not 0<=i<lp.shape[1] for i in ids)
        or len(set(ids))!=len(ids) or not isinstance(blank,(int,np.integer)) or not 0<=blank<lp.shape[1]
        or np.isnan(lp).any() or np.isposinf(lp).any() or not np.isfinite(w).all() or (w<=0).any() or (w>1).any()
        or not np.allclose(np.logaddexp.reduce(lp,axis=1),0,atol=2e-6,rtol=0)):
        raise ValueError("invalid region gate")
    out=lp.copy()
    with np.errstate(divide='ignore',invalid='ignore'):
        removed=np.logaddexp.reduce(lp[:,ids],axis=1)+np.log1p(-w)
    out[:,ids]+=np.log(w)[:,None]
    out[:,blank]=np.logaddexp(lp[:,blank],removed)
    return out
