"""Exact emitted-sequence mass, marginalizing segment paths with blank deletion."""
import numpy as np

def exact_mass(scores,seq):
    x=np.asarray(scores,dtype=np.float64)
    if x.ndim!=3 or min(x.shape)<1 or x.shape[-1]<2 or not np.isfinite(x).all():raise ValueError("invalid segment potentials")
    T,D,C=x.shape;seq=list(seq);K=len(seq)
    if any(type(c)!=int or not 0<c<C for c in seq):raise ValueError("invalid emitted token")
    if K>T:return -np.inf
    dp=np.full((T+1,K+1),-np.inf);dp[0,0]=0.
    for t in range(1,T+1):
        for dur in range(1,min(t,D)+1):
            s=x[t-1,dur-1]
            dp[t]=np.logaddexp(dp[t],dp[t-dur]+s[0])
            if K:dp[t,1:]=np.logaddexp(dp[t,1:],dp[t-dur,:-1]+s[seq])
    return float(dp[T,K])
