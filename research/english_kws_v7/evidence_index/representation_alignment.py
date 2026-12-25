"""Research-only physical clock alignment and train-only shared teacher subspace."""
import numpy as np

def conv_clock(kernels,strides):
    if len(kernels)!=len(strides)or not kernels or any(not isinstance(k,int)or k<1 for k in (*kernels,*strides)):raise ValueError('invalid convolution clock')
    rf=1;jump=1
    for k,s in zip(kernels,strides):rf+=(k-1)*jump;jump*=s
    return rf,jump

def align_clock(x,source_center,source_hop,target_centers):
    """Interpolate only physically supported centers. No edge extrapolation."""
    a=np.asarray(x,float);t=np.asarray(target_centers,float)
    if a.ndim!=2 or len(a)<1 or not np.isfinite(a).all()or t.ndim!=1 or not np.isfinite(t).all()or not np.isfinite(source_center)or not np.isfinite(source_hop)or source_hop<=0:raise ValueError('invalid clocks')
    u=(t-source_center)/source_hop;ok=(u>=0)&(u<=len(a)-1)
    index=np.clip(np.floor(u),0,len(a)-1).astype(int);j=np.minimum(index+1,len(a)-1);f=np.clip(u-index,0,1)
    out=a[index]*(1-f[:,None])+a[j]*f[:,None];out[~ok]=0
    return out,ok

def weighted_pca(x,w,rank,regularization=.02):
    a=np.asarray(x,float);w=np.asarray(w,float)
    if a.ndim!=2 or w.shape!=(len(a),)or not len(a)or not np.isfinite(a).all()or not np.isfinite(w).all()or np.any(w<=0)or not isinstance(rank,int)or not 1<=rank<=min(a.shape)or not np.isfinite(regularization)or regularization<0:raise ValueError('invalid weighted PCA')
    w=w/w.sum();m=w@a;z=a-m
    v,Q=np.linalg.eigh((z*w[:,None]).T@z);v=v[-rank:][::-1];Q=Q[:,-rank:][:,::-1]
    if v[-1]<=1e-12:raise ValueError('insufficient rank')
    ridge=regularization*float(v.mean())
    W=Q/np.sqrt(v+ridge)[None,:]
    return m,W,v

def shared_cca(x,y,w,rank,pca_rank=64,permutation=None):
    """Regularized CCA with training-only PCA whitening.

    Reindex only the cross-covariance for a matched-marginal placebo. Permutation
    must preserve row weights, otherwise source marginals would change.
    """
    a=np.asarray(x,float);b=np.asarray(y,float);w=np.asarray(w,float)
    if a.ndim!=2 or b.ndim!=2 or len(a)!=len(b)or not isinstance(rank,int)or not 1<=rank<=pca_rank:raise ValueError('invalid shared subspace inputs')
    ma,A,va=weighted_pca(a,w,pca_rank);mb,B,vb=weighted_pca(b,w,pca_rank)
    aa=(a-ma)@A;bb=(b-mb)@B;w=w/w.sum()
    if permutation is not None:
        p=np.asarray(permutation)
        if p.shape!=(len(a),)or p.dtype.kind not in 'iu' or not np.array_equal(np.sort(p),np.arange(len(a)))or not np.allclose(w,w[p],rtol=0,atol=1e-12):raise ValueError('permutation must preserve complete row weights')
        bb=bb[p]
    U,S,V=np.linalg.svd((aa*w[:,None]).T@bb,full_matrices=False)
    return ma,A@U[:,:rank],mb,B@V[:rank].T,S[:rank]

def weighted_correlation(a,b,w):
    a=np.asarray(a,float);b=np.asarray(b,float);w=np.asarray(w,float)
    if a.shape!=b.shape or a.ndim!=2 or w.shape!=(len(a),)or not np.isfinite(a).all()or not np.isfinite(b).all()or np.any(w<=0)or not np.isfinite(w).all():raise ValueError('invalid correlation')
    w=w/w.sum();a=a-w@a;b=b-w@b
    return np.sum(w[:,None]*a*b,axis=0)/np.maximum(np.sqrt(np.sum(w[:,None]*a*a,axis=0)*np.sum(w[:,None]*b*b,axis=0)),1e-15)

def supervised_projection(x,soft_labels,w,rank,label_floor=.05):
    """Weighted reduced-rank label covariance directions, train-only.

    Soft labels are weak training supervision, not independent acoustic truth.
    The caller chooses a representation/whitening; this function does not use
    held labels or select a deployment model.
    """
    a=np.asarray(x,float);y=np.asarray(soft_labels,float);w=np.asarray(w,float)
    if a.ndim!=2 or y.ndim!=2 or len(a)!=len(y)or w.shape!=(len(a),)or not np.isfinite(a).all()or not np.isfinite(y).all()or not np.isfinite(w).all()or np.any(w<=0)or np.any(y<0)or not np.allclose(y.sum(1),1,atol=1e-6,rtol=0)or not isinstance(rank,int)or not 1<=rank<=min(a.shape[1],y.shape[1])or not np.isfinite(label_floor)or label_floor<=0:raise ValueError('invalid supervised subspace')
    w=w/w.sum();m=w@a;z=a-m;b=y-w@y
    b=b/np.maximum(np.sqrt(w@(b*b)),label_floor)
    U,S,V=np.linalg.svd((z*w[:,None]).T@b,full_matrices=False)
    if S[rank-1]<=1e-12:raise ValueError('insufficient supervised rank')
    return m,U[:,:rank],S[:rank]
