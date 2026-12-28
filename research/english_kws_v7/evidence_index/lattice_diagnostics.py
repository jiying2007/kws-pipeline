"""Offline weighted CTC path-posterior diagnostics; no model or target admission."""
from __future__ import annotations
import numpy as np

def rank_mass(log_probs,ids,weights):
    """Conditional posterior of emitted support slot at each lattice position.

    Rows sum to one on valid paths. Positions are hard-run boundaries; slots
    represent the pooled rank ordering, not calibrated acoustic confidence.
    """
    lp=np.asarray(log_probs,dtype=np.float64);ids=np.asarray(ids);w=np.asarray(weights,dtype=np.float64)
    if lp.ndim!=2 or ids.ndim!=2 or ids.shape!=w.shape or not len(lp) or not len(ids):raise ValueError("bad shapes")
    T,C=lp.shape;J,S=ids.shape
    if not np.issubdtype(ids.dtype,np.integer) or np.any(ids<=0) or np.any(ids>=C) or not np.isfinite(lp).all() or not np.isfinite(w).all() or np.any(w<=0) or not np.allclose(w.sum(1),1,rtol=1e-6,atol=1e-6):
        raise ValueError("bad support")
    if S>1 and np.any(np.diff(np.sort(ids,axis=1),axis=1)==0):raise ValueError("duplicate support")
    neg=-np.inf;lw=np.log(w);diff=ids[:-1,:,None]!=ids[1:,None,:]
    # F[t] is state after consuming the first t frames.
    B=np.full((T+1,J+1),neg);N=np.full((T+1,J,S),neg);B[0,0]=0
    E=np.full((T,J,S),neg) # total entry alpha before the emission
    for t in range(T):
        f=lp[t]
        B[t+1]=np.logaddexp(B[t],np.r_[neg,np.logaddexp.reduce(N[t],axis=1)])+f[0]
        shift=np.full((J,S),neg)
        if J>1:shift[1:]=np.logaddexp.reduce(np.where(diff,N[t,:-1,:,None],neg),axis=1)
        E[t]=np.logaddexp(B[t,:-1,None],shift)+lw+f[ids]
        N[t+1]=np.logaddexp(N[t]+f[ids],E[t])
    z=np.logaddexp(B[T,J],np.logaddexp.reduce(N[T,J-1]))
    if not np.isfinite(z):raise ValueError("no valid CTC lattice path")
    # Backward states after consuming frame t. Only entries accrue rank mass.
    bb=np.full(J+1,neg);nn=np.full((J,S),neg);bb[-1]=0;nn[-1]=0
    result=np.full((J,S),neg)
    for t in range(T-1,-1,-1):
        f=lp[t]
        result=np.logaddexp(result,E[t]+nn-z)
        entry=lw+f[ids]+nn
        bnew=bb+f[0];bnew[:-1]=np.logaddexp(bnew[:-1],np.logaddexp.reduce(entry,axis=1))
        nnew=np.logaddexp(nn+f[ids],bb[1:,None]+f[0])
        if J>1:nnew[:-1]=np.logaddexp(nnew[:-1],np.logaddexp.reduce(np.where(diff,entry[1:,None,:],neg),axis=2))
        bb,nn=bnew,nnew
    mass=np.exp(result)
    if not np.allclose(mass.sum(1),1.,atol=1e-8,rtol=1e-8) or not np.isclose(bb[0],z,atol=1e-8):raise ValueError("posterior mass inconsistency")
    return mass,float(-z)
