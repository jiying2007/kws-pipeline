"""Probability-space contiguous path mass for thresholded exact mining.

Under normalized log probabilities and <=80 frames, a float64 underflow
cannot remove any window above the fixed .06 threshold. The recurrence
is equivalent to the log-sum-exp path DP for values in range.
"""
import numpy as np,math
def batch_grid(z,queries,ends):
    q=np.asarray(queries,dtype=np.int64);u=q.shape[1];Q=len(q)
    out=np.full((Q,len(ends),4),-1e6)
    p=np.exp(z)
    for k,m in enumerate((4,6,8,10)):
        n=m*u;ix=np.flatnonzero(ends>=n)
        if not len(ix):continue
        w=p[ends[ix,None]-n+np.arange(n)]
        x=np.take(w,q,axis=2)
        v=np.zeros((len(ix),Q,u));v[:,:,0]=x[:,0,:,0]
        for t in range(1,n):
            v[:,:,1:]+=v[:,:,:-1].copy()
            v*=x[:,t,:,:]
        with np.errstate(divide='ignore'):
            out[:,ix,k]=((np.log(v[:,:,-1])-math.log(math.comb(n-1,u-1)))/n).T
    return out
