"""Frozen utterance query retrieval, not streaming KWS or pronunciation truth."""
import numpy as np

def unit_rows(x):
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=2 or min(x.shape)<1 or not np.isfinite(x).all():
        raise ValueError('invalid feature sequence')
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)

def dtw_distance(x,y):
    """Symmetric endpoint-constrained DTW of normalized rows.
    Diagonal/horizontal/vertical moves, cost normalized by fixed n+m.
    """
    a,b=unit_rows(x),unit_rows(y)
    if a.shape[1]!=b.shape[1]:raise ValueError('incompatible feature dimensions')
    c=np.clip(1-a@b.T,0,2)
    n,m=c.shape
    # Vectorized anti-diagonal DP; no clipping of duration or path.
    d=np.full((n+1,m+1),np.inf);d[0,0]=0
    for k in range(2,n+m+1):
        i=np.arange(max(1,k-m),min(n,k-1)+1);j=k-i
        d[i,j]=c[i-1,j-1]+np.minimum(np.minimum(d[i-1,j],d[i,j-1]),d[i-1,j-1])
    return float(d[n,m]/(n+m))

def rank_auc(positive,negative):
    """Tie-aware pairwise AUC; no threshold fitting."""
    p,n=np.asarray(positive,dtype=float),np.asarray(negative,dtype=float)
    if p.ndim!=1 or n.ndim!=1 or not len(p) or not len(n) or not np.isfinite(p).all() or not np.isfinite(n).all():
        raise ValueError('invalid score sets')
    return float(np.mean((p[:,None]>n[None,:])+0.5*(p[:,None]==n[None,:])))
