"""Exact whole-transcript CTC probability partition; no event/streaming inference."""
import numpy as np
from scipy.special import logsumexp

def ctc_logprob(logp, seq):
    p=np.asarray(logp,dtype=np.float64)
    seq=tuple(seq)
    if p.ndim!=2 or not len(p) or not np.isfinite(p).all():
        raise ValueError("invalid posterior")
    if any(not isinstance(x,(int,np.integer)) or x<=0 or x>=p.shape[1] for x in seq):
        raise ValueError("invalid nonblank sequence")
    p=p-logsumexp(p,axis=1,keepdims=True)
    z=np.zeros(2*len(seq)+1,dtype=int);z[1::2]=seq
    a=np.full(len(z),-np.inf);a[0]=0
    skip=(z!=0);skip[:2]=False
    skip[2:] &= z[2:]!=z[:-2]
    for frame in p:
        one=np.r_[-np.inf,a[:-1]]
        two=np.full_like(a,-np.inf)
        if len(a)>2: two[2:]=np.where(skip[2:],a[:-2],-np.inf)
        a=np.logaddexp(np.logaddexp(a,one),two)+frame[z]
    return float(logsumexp(a[-2:] if seq else a))

def partition(logp, ref, foil):
    if tuple(ref)==tuple(foil): raise ValueError("overlapping bins")
    a,b=ctc_logprob(logp,ref),ctc_logprob(logp,foil)
    total=float(np.logaddexp(a,b))
    if total>1e-10: raise ValueError("probability partition overflow")
    total=min(total,0.)
    other=-np.expm1(total)
    return {'log_ref':a,'log_foil':b,'ref':float(np.exp(a)),'foil':float(np.exp(b)),
            'other':float(other),'conditional':None if not np.isfinite(total) else float(np.exp(a-total))}
