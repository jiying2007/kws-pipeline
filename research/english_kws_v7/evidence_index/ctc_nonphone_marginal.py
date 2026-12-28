"""Collapse explicitly named nonphone classes into the CTC blank.
Unknown tokens are preserved unless explicitly listed by the caller.
Input columns and original IDs are retained; ignored columns become -inf.
"""
import numpy as np

def marginalize(logp, blank, nonphones):
    x=np.asarray(logp,dtype=float)
    if x.ndim!=2 or x.shape[0]==0 or np.isnan(x).any() or np.isposinf(x).any():
        raise ValueError("invalid log posterior")
    ids=[blank,*nonphones]
    if any(isinstance(i,bool) or not isinstance(i,(int,np.integer)) or not 0<=i<x.shape[1] for i in ids):
        raise ValueError("invalid nonphone class")
    if len(set(ids))!=len(ids):
        raise ValueError("duplicate nonphone class")
    out=x.copy()
    out[:,blank]=np.logaddexp.reduce(x[:,ids],axis=1)
    out[:,ids[1:]]=-np.inf
    return out
