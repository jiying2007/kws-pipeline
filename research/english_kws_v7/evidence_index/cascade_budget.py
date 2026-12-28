"""Calibrate a deterministic maximum-score threshold under a call budget."""
import numpy as np
def threshold_for_budget(scores,fraction):
    a=np.asarray(scores,dtype=float)
    if a.ndim!=1 or len(a)==0 or not np.isfinite(a).all()or not 0<=fraction<=1:raise ValueError("invalid budget")
    n=int(np.floor(len(a)*fraction))
    if n==0:return float(np.nextafter(a.max(),np.inf))
    if n==len(a):return float(a.min())
    # A tie cannot exceed the registered budget.
    return float(np.nextafter(np.sort(a)[::-1][n],np.inf))
def causal_subsequence_score(lp,tokens):
    """Viterbi-like ordered token peak score, no probability or CTC claim."""
    p=np.asarray(lp,dtype=float);q=np.asarray(tokens,dtype=int)
    if p.ndim!=2 or q.ndim!=1 or not len(q)or np.any(q<=0)or np.any(q>=p.shape[1])or not np.isfinite(p).all():raise ValueError("invalid input")
    if len(p)<len(q):return -1e9
    dp=np.maximum.accumulate(p[:,q[0]])
    for k in q[1:]:
        dp=np.maximum.accumulate(np.r_[-np.inf,dp[:-1]]+p[:,k])
    return float(dp[-1]/len(q))
