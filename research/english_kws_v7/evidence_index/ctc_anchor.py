"""Exact CTC mass for paths visiting one intended phone state inside a window."""
from __future__ import annotations
import numpy as np
def anchor_mass(log_probs, labels, position, mask, blank=0):
    """Return total sequence log mass and subset touching selected state on mask.

    A timing hypothesis diagnostic; not a new decoder or label-admission rule.
    """
    lp=np.asarray(log_probs,dtype=np.float64);lab=tuple(labels);mk=np.asarray(mask)
    if lp.ndim!=2 or lp.shape[0]<1 or mk.shape!=(len(lp),) or mk.dtype!=np.bool_ or not 0<=blank<lp.shape[1] or not isinstance(position,int) or not 0<=position<len(lab) or any(not isinstance(y,(int,np.integer)) or y==blank or not 0<=y<lp.shape[1] for y in lab) or np.isnan(lp).any() or np.isposinf(lp).any():raise ValueError("invalid CTC anchor")
    seq=[blank]
    for y in lab:seq.extend([y,blank])
    S=len(seq);anchor=2*position+1
    pred=[tuple([s]+([s-1] if s else [])+([s-2] if s>=2 and seq[s]!=blank and seq[s]!=seq[s-2] else [])) for s in range(S)]
    prev=np.full((S,2),-np.inf)
    prev[0,0]=lp[0,blank];prev[1,int(mk[0] and anchor==1)]=lp[0,seq[1]]
    for t in range(1,len(lp)):
        nxt=np.full_like(prev,-np.inf)
        for s in range(S):
            a=np.logaddexp.reduce(prev[list(pred[s])],axis=0)+lp[t,seq[s]]
            if s==anchor and mk[t]:nxt[s,1]=np.logaddexp.reduce(a)
            else:nxt[s]=a
        prev=nxt
    z=np.logaddexp.reduce(prev[-2:],axis=0);return float(np.logaddexp.reduce(z)),float(z[1])
