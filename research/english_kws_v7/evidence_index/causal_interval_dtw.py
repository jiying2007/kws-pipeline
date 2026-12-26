"""Exact bounded full-template interval DTW on every causal endpoint.
Min cumulative cost and deterministic diagonal/vertical/horizontal tie order;
normalize only after choosing the minimum cumulative path as in full_dtw.
"""
import numpy as np
def interval_dtw(cost,max_ticks):
    c=np.asarray(cost,float)
    if c.ndim!=2 or not c.size or not np.isfinite(c).all() or np.any(c<0) or not isinstance(max_ticks,(int,np.integer)) or max_ticks<1:raise ValueError('bad DTW input')
    T,L=c.shape;W=min(T,max_ticks);prev=np.full((W,L),np.inf);pl=np.zeros((W,L),np.int32);out=np.full((T,W),np.inf)
    for t in range(T):
        d=np.full_like(prev,np.inf);ln=np.zeros_like(pl);k=min(W,t+1)
        d[0,0]=c[t,0];ln[0,0]=1
        d[1:k,0]=prev[:k-1,0]+c[t,0];ln[1:k,0]=pl[:k-1,0]+1
        for j in range(1,L):
            d[0,j]=d[0,j-1]+c[t,j];ln[0,j]=ln[0,j-1]+1
            v=np.stack((prev[:k-1,j-1],prev[:k-1,j],d[1:k,j-1]));u=np.argmin(v,axis=0);ii=np.arange(k-1);ps=np.stack((pl[:k-1,j-1],pl[:k-1,j],ln[1:k,j-1]))
            d[1:k,j]=v[u,ii]+c[t,j];ln[1:k,j]=ps[u,ii]+1
        out[t,:k]=d[:k,-1]/ln[:k,-1];prev,pl=d,ln
    return out
