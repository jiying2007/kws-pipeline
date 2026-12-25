"""Train-only source-balanced standardization and PCA for frozen representations."""
import numpy as np

def fit_frozen_projection(sequences, rank=None):
    seq=[np.asarray(a,dtype=np.float64)for a in sequences]
    if not seq or any(x.ndim!=2 or len(x)==0 or not np.isfinite(x).all() for x in seq):raise ValueError('invalid sequences')
    d=seq[0].shape[1]
    if d<1 or any(x.shape[1]!=d for x in seq):raise ValueError('inconsistent dimensions')
    if rank is not None and (type(rank)!=int or not 1<=rank<=d):raise ValueError('bad rank')
    # Equal utterance weight; source quota in experiment is equal.
    mu=np.mean([x.mean(0)for x in seq],axis=0)
    var=np.mean([((x-mu)**2).mean(0)for x in seq],axis=0);sd=np.sqrt(np.maximum(var,1e-8))
    if rank is None:return dict(mu=mu,sd=sd,basis=np.empty((d,0)),scale=np.empty(0))
    cov=np.zeros((d,d))
    for x in seq:
        z=(x-mu)/sd;cov+=z.T@z/len(z)/len(seq)
    e,v=np.linalg.eigh(cov);order=np.argsort(e)[::-1][:rank];basis=v[:,order];scale=np.sqrt(np.maximum(e[order],1e-8))
    # Eigenvector sign convention for reproducibility, not uniqueness on repeated eigenvalues.
    j=np.argmax(np.abs(basis),axis=0);basis*=np.where(basis[j,np.arange(rank)]<0,-1.,1.)
    return dict(mu=mu,sd=sd,basis=basis,scale=scale)

def transform(x, p):
    a=(np.asarray(x,dtype=np.float64)-p['mu'])/p['sd']
    return a if not p['basis'].shape[1] else (a@p['basis'])/p['scale']
