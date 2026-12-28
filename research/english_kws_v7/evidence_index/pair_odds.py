"""Fine phoneme pair correction with invariant total pair mass and blank."""
from __future__ import annotations
import numpy as np
def correct_pair(log_probs, score, a, b, method="add"):
    """Score is a fixed external local contrast log-odds contribution.

    add: new pair log-odds = old log-odds + score.
    replace: new pair log-odds = score. All other columns unchanged.
    This is offline diagnostic, not a calibrated posterior by itself.
    """
    lp=np.asarray(log_probs,dtype=np.float64);s=np.asarray(score,dtype=np.float64)
    if lp.ndim!=2 or s.shape!=(len(lp),) or not np.isfinite(lp).all() or not np.isfinite(s).all() or not isinstance(a,int) or not isinstance(b,int) or a==b or not 0<a<lp.shape[1] or not 0<b<lp.shape[1] or method not in ('add','replace'):raise ValueError("invalid pair correction")
    mass=np.logaddexp(lp[:,a],lp[:,b]);odds=s+(lp[:,a]-lp[:,b] if method=='add' else 0)
    out=lp.copy();out[:,a]=mass-np.logaddexp(0,-odds);out[:,b]=mass-np.logaddexp(0,odds)
    return out
