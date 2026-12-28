"""Bounded full-interval DTW for offline enrollment diagnostics.
No hidden voice/source normalization or label-based timing in scoring.
"""
import numpy as np

def full_dtw(cost):
    c=np.asarray(cost,float)
    if c.ndim!=2 or not c.size or not np.isfinite(c).all() or np.any(c<0):raise ValueError('invalid cost')
    n,m=c.shape
    d=np.full((n+1,m+1),np.inf);steps=np.zeros((n+1,m+1),np.int32);d[0,0]=0
    for k in range(2,n+m+1):
        i=np.arange(max(1,k-m),min(n,k-1)+1);j=k-i
        v=np.stack([d[i-1,j-1],d[i-1,j],d[i,j-1]])
        u=np.argmin(v,axis=0);ii=i-(u!=2);jj=j-(u!=1)
        d[i,j]=d[ii,jj]+c[i-1,j-1];steps[i,j]=steps[ii,jj]+1
    return float(d[n,m]/steps[n,m]),int(steps[n,m])

def cosine_cost(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float)
    if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[1] or not len(a) or not len(b) or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('bad representations')
    a=a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12);b=b/np.maximum(np.linalg.norm(b,axis=1,keepdims=True),1e-12)
    return np.clip(1-a@b.T,0,2)

def competing_template_scores(distances):
    """Distance rows correspond to role 0, role 1 and explicit omission.
    Min distance per role across prespecified enrollments. Positive score
    requires a complete candidate beat the omission class; it is not a
    calibrated probability.
    """
    d=np.asarray(distances,float)
    if d.ndim!=2 or d.shape[0]!=3 or not d.shape[1] or not np.isfinite(d).all() or np.any(d<0):raise ValueError('invalid distances')
    a=d.min(axis=1);role=int(np.argmin(a[:2]));return role,float(a[2]-a[role]),a.tolist()
