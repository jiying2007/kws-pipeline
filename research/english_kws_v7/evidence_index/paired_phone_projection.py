"""Train-only matched-pair nuisance projection for frozen phone features.

The paired differences need the same reference token, not necessarily the
same acoustic realization. Removing top directions can remove phonetic
information too; dimensionality-matched random control is mandatory.
"""
import numpy as np

def paired_basis(left,right,rank):
    a=np.asarray(left,dtype=np.float64);b=np.asarray(right,dtype=np.float64)
    if a.ndim!=2 or a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all() or type(rank)!=int or not 0<rank<=min(a.shape):
        raise ValueError("invalid paired feature matrix or rank")
    _,s,v=np.linalg.svd(a-b,full_matrices=False)
    if s[rank-1]<=max(a.shape)*np.finfo(s.dtype).eps*s[0]:raise ValueError("rank deficient paired differences")
    return v[:rank].T,s

def random_basis(width,rank,seed):
    if type(width)!=int or type(rank)!=int or not 0<rank<=width:raise ValueError("invalid random projection rank")
    q,_=np.linalg.qr(np.random.default_rng(seed).standard_normal((width,rank)),mode='reduced')
    return q

def remove_subspace(features,basis):
    x=np.asarray(features,dtype=np.float64);q=np.asarray(basis,dtype=np.float64)
    if x.ndim!=2 or q.ndim!=2 or x.shape[1]!=q.shape[0] or not np.isfinite(x).all() or not np.isfinite(q).all() or not np.allclose(q.T@q,np.eye(q.shape[1]),atol=1e-8,rtol=1e-8):raise ValueError("invalid orthogonal basis")
    return x-(x@q)@q.T
