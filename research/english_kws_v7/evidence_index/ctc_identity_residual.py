"""Blank-mass-preserving CTC identity residual and exact reference posterior.

The reference posterior is for training/diagnostics only. At inference no
reference is supplied. Blank mass is preserved, not the whole output length:
nonblank identity changes can alter repeated-token collapse.
"""
import numpy as np
import torch

def conditional_residual(base_logits,delta):
    if base_logits.ndim<2 or base_logits.shape[-1]<2 or delta.shape!=base_logits.shape[:-1]+(base_logits.shape[-1]-1,) or not torch.isfinite(base_logits).all() or not torch.isfinite(delta).all():
        raise ValueError("invalid residual tensors")
    lp=base_logits.log_softmax(-1)
    mass=torch.logsumexp(lp[...,1:],dim=-1,keepdim=True)
    cond=(base_logits[...,1:]+delta).log_softmax(-1)
    return torch.cat((lp[...,:1],mass+cond),dim=-1)

def reference_posterior(log_probs,labels,return_states=False):
    """Exact per-frame label occupancy given a complete reference CTC path.

    Float64 log-domain DP; alpha includes current emission, beta excludes it.
    Empty references allowed; adjacent repeats require intervening blank.
    Returns (log-likelihood, normalized [T,C] label marginals).
    """
    x=np.asarray(log_probs,dtype=np.float64);ref=list(labels)
    if x.ndim!=2 or min(x.shape)<1 or x.shape[1]<2 or not np.isfinite(x).all() or not np.allclose(np.logaddexp.reduce(x,axis=1),0,atol=1e-5,rtol=0):
        raise ValueError("invalid log-probabilities")
    T,C=x.shape
    if any(type(i)!=int or not 0<i<C for i in ref) or len(ref)+sum(a==b for a,b in zip(ref,ref[1:]))>T:
        raise ValueError("invalid/unreachable reference")
    y=np.zeros(2*len(ref)+1,dtype=int);y[1::2]=ref;S=len(y)
    alpha=np.full((T,S),-np.inf);alpha[0,0]=x[0,0]
    if S>1:alpha[0,1]=x[0,y[1]]
    for t in range(1,T):
        for j,c in enumerate(y):
            a=alpha[t-1,j]
            if j>=1:a=np.logaddexp(a,alpha[t-1,j-1])
            if j>=2 and c and c!=y[j-2]:a=np.logaddexp(a,alpha[t-1,j-2])
            alpha[t,j]=a+x[t,c]
    z=float(np.logaddexp.reduce(alpha[-1,-min(2,S):]))
    if not np.isfinite(z):raise ValueError("unreachable reference")
    beta=np.full((T,S),-np.inf);beta[-1,-min(2,S):]=0.
    for t in range(T-2,-1,-1):
        for j,c in enumerate(y):
            a=beta[t+1,j]+x[t+1,c]
            if j+1<S:a=np.logaddexp(a,beta[t+1,j+1]+x[t+1,y[j+1]])
            if j+2<S and y[j+2] and y[j+2]!=c:a=np.logaddexp(a,beta[t+1,j+2]+x[t+1,y[j+2]])
            beta[t,j]=a
    out=np.zeros((T,C),dtype=np.float64);state=np.exp(alpha+beta-z)
    for j,c in enumerate(y):out[:,c]+=state[:,j]
    if not np.allclose(out.sum(1),1.,atol=1e-7,rtol=0):raise ArithmeticError("posterior mass mismatch")
    return (z,out,state) if return_states else (z,out)
