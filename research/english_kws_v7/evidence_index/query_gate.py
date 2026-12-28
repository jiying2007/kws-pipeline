"""Bounded query-conditioned cheap features for a second-stage invocation gate."""
import numpy as np
from cascade_budget import causal_subsequence_score
def gate_features(lp,query,prob):
    a=np.asarray(lp,dtype=float);q=tuple(query)
    if a.ndim!=2 or not len(a)or len(q)<4:raise ValueError("insufficient query")
    mid=max(2,len(q)//2);h=q[:mid];t=q[mid:]
    def logp(seq):return np.log(max(1e-20,prob(a,seq)))
    return np.array([logp(q),logp(h),logp(t),causal_subsequence_score(a,q),causal_subsequence_score(a,h),causal_subsequence_score(a,t),float(np.mean(np.max(a[:,q],axis=0))),float(np.min(np.max(a[:,q],axis=0))),len(q),np.log1p(len(a))],dtype=float)
