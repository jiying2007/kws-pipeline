"""Bounded causal interval pooling for normalized query-embedding comparison."""
import numpy as np
def interval_cosine_distance(h,W,b,Q,min_ticks=5,max_ticks=35):
    h,W,b,Q=map(lambda a:np.asarray(a,float),(h,W,b,Q))
    if h.ndim!=2 or W.shape[0]!=h.shape[1]or W.ndim!=2 or b.shape!=(W.shape[1],)or Q.ndim!=2 or Q.shape[1]!=W.shape[1]or not all(np.isfinite(a).all()for a in (h,W,b,Q))or not 1<=min_ticks<=max_ticks:raise ValueError('invalid bounded interval')
    # Project once per tick; linear mean commutes. Normalize only AFTER complete interval mean.
    x=h@W;cs=np.r_[np.zeros((1,x.shape[1])),np.cumsum(x,axis=0)]
    normQ=Q/np.maximum(np.linalg.norm(Q,axis=1,keepdims=True),1e-8)
    T=len(h);D=np.full((T,min(max_ticks,T),len(Q)),np.inf)
    for a in range(min_ticks-1,D.shape[1]):
        ends=np.arange(a,T);m=(cs[ends+1]-cs[ends-a])/(a+1)+b
        m/=np.maximum(np.linalg.norm(m,axis=1,keepdims=True),1e-8)
        D[ends,a]=1-np.clip(m@normQ.T,-1,1)
    return D
