"""Weak timing diagnostic: ordered distinct frame centers and segment pooling."""
import numpy as np

def ordered_centers(times,grid):
    """Minimum squared displacement for a strictly ordered assignment.

    Caller-supplied times are weak reference timing, not independently
    detected boundaries. Fail if the grid cannot host every token.
    """
    t=np.asarray(times,dtype=np.float64);g=np.asarray(grid,dtype=np.float64)
    if t.ndim!=1 or g.ndim!=1 or not len(t) or len(g)<len(t) or not np.isfinite(t).all() or not np.isfinite(g).all() or np.any(np.diff(t)<=0) or np.any(np.diff(g)<=0):
        raise ValueError('invalid ordered grid')
    K,T=len(t),len(g);d=(t[:,None]-g[None,:])**2;dp=np.full((K,T),np.inf);back=np.full((K,T),-1,int);dp[0]=d[0]
    for i in range(1,K):
        best=np.inf;idx=-1
        for j in range(i,T):
            if dp[i-1,j-1]<best:best=dp[i-1,j-1];idx=j-1
            dp[i,j]=best+d[i,j];back[i,j]=idx
    j=int(dp[-1].argmin());out=[j]
    for i in range(K-1,0,-1):j=int(back[i,j]);out.append(j)
    out=np.array(out[::-1]);assert np.all(np.diff(out)>0)
    return out

def boundaries(centers,total,margin=2):
    """Partitions one weak-envelope interval midway between ordered centers."""
    c=np.asarray(centers)
    if c.ndim!=1 or not len(c) or c.dtype.kind not in 'iu' or not isinstance(total,int) or not isinstance(margin,int) or margin<0 or np.any(np.diff(c)<=0) or c[0]<0 or c[-1]>=total:raise ValueError('invalid centers')
    return np.r_[max(0,int(c[0])-margin),(c[:-1]+c[1:]+1)//2,min(total,int(c[-1])+margin+1)].astype(int)

def pool_segments(features,edges):
    x=np.asarray(features);b=np.asarray(edges)
    if x.ndim!=2 or b.ndim!=1 or len(b)<2 or b.dtype.kind not in 'iu' or b[0]<0 or b[-1]>len(x) or np.any(np.diff(b)<=0) or not np.isfinite(x).all():raise ValueError('invalid segments')
    return np.stack([x[a:c].mean(0) for a,c in zip(b[:-1],b[1:])])
