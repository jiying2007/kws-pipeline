"""Globally normalized zero-order segmental CRF with learned duration classes.

Blank and emitted-phone duration tables are distinct. The denominator must
sum every label and segmentation; it no longer depends on length alone.
No reference length is used for open decoding.
"""
import math
import numpy as np
import torch
from segmental_readout import segment_scores

def scores(logits, duration_logits):
    if duration_logits.ndim!=2 or duration_logits.shape[0]!=2 or duration_logits.shape[1]<1 or not torch.isfinite(duration_logits).all():
        raise ValueError("invalid duration table")
    D=duration_logits.shape[1]
    s=segment_scores(logits,D)+math.log(D)
    d=duration_logits.log_softmax(-1)[:,:s.shape[1]].T
    return s+torch.cat([d[:,0:1],d[:,1:2].expand(-1,logits.shape[-1]-1)],1)[None,:,None,:]

def safe_lse(x,dim):
    finite=torch.isfinite(x).any(dim=dim,keepdim=True)
    z=torch.logsumexp(torch.where(finite,x,torch.zeros_like(x)),dim=dim)
    return z.masked_fill(~finite.squeeze(dim),-torch.inf)

def nll(logits,lengths,labels,label_lengths,duration_logits):
    T,B,C=logits.shape
    if lengths.shape!=(B,) or labels.ndim!=2 or labels.shape[0]!=B or label_lengths.shape!=(B,) or any(x.dtype!=torch.long for x in (lengths,labels,label_lengths)):
        raise ValueError("invalid lengths")
    K=labels.shape[1];mask=torch.arange(K,device=logits.device)[None,:]<label_lengths[:,None]
    if not ((lengths>=1)&(lengths<=T)&(label_lengths>=0)&(label_lengths<=K)&(label_lengths<=lengths)).all() or not ((labels[mask]>0)&(labels[mask]<C)).all():
        raise ValueError("invalid reference")
    s=scores(logits,duration_logits);D=s.shape[1];all_labels=torch.logsumexp(s,-1)
    dp=[torch.cat([logits.new_zeros((B,1)),logits.new_full((B,K),-torch.inf)],1)]
    z=[logits.new_zeros(B)]
    for t in range(1,T+1):
        k=min(t,D);p=torch.stack(dp[t-k:t][::-1]);q=s[t-1,:k]
        stay=p+q[:,:,0,None]
        emit=p[:,:,:-1]+q.gather(-1,labels.clamp(0,C-1)[None].expand(k,-1,-1))
        emit=emit.masked_fill(~mask[None],-torch.inf)
        emit=torch.cat([logits.new_full((k,B,1),-torch.inf),emit],2)
        dp.append(safe_lse(torch.cat([stay,emit],0),0))
        z.append(torch.logsumexp(torch.stack(z[t-k:t][::-1])+all_labels[t-1,:k],0))
    ix=torch.arange(B,device=logits.device)
    return torch.stack(z)[lengths,ix]-torch.stack(dp)[lengths,ix,label_lengths]

def viterbi(logits,duration_logits,oracle_count=None):
    """Best path; optional reference count is diagnostic only, never a decoder."""
    x=np.asarray(logits,dtype=float);d=np.asarray(duration_logits,dtype=float)
    if x.ndim!=2 or min(x.shape)<1 or x.shape[1]<2 or d.ndim!=2 or d.shape[0]!=2 or d.shape[1]<1 or not np.isfinite(x).all() or not np.isfinite(d).all():
        raise ValueError("invalid input")
    T,C=x.shape;D=d.shape[1]
    if oracle_count is not None and (not isinstance(oracle_count,int) or not 0<=oracle_count<=T):
        raise ValueError("unreachable count")
    K=T if oracle_count is None else oracle_count
    d=d-np.logaddexp.reduce(d,axis=1)[:,None]
    pref=np.r_[np.zeros((1,C)),x.cumsum(0)]
    best=np.full((T+1,1 if oracle_count is None else K+1),-np.inf);best[0,0]=0
    back={}
    for t in range(1,T+1):
        for dur in range(1,min(t,D)+1):
            p=(pref[t]-pref[t-dur])/dur;p-=np.logaddexp.reduce(p)
            p[0]+=d[0,dur-1];p[1:]+=d[1,dur-1]
            c=int(p[1:].argmax()+1)
            for label in (0,c):
                shift=int(label!=0 and oracle_count is not None)
                vals=best[t-dur,:len(best[t])-shift]+p[label]
                target=best[t,shift:]
                take=np.flatnonzero(vals>target)
                target[take]=vals[take]
                for k in take:back[t,int(k)+shift]=(dur,label,int(k))
    k=0 if oracle_count is None else K;t=T;path=[]
    while t:
        dur,label,prev=back[t,k];path.append((t-dur,t,label));t-=dur;k=prev
    path.reverse()
    return [r[2] for r in path if r[2]],path

def count_logposterior(logits,duration_logits):
    """Exact label-count marginal over all segment paths, no reference count.
    
    O(T^2 D) scalar-state DP using blank vs sum of all phone probabilities.
    Count modes are not sequence modes; this is a research decoder factor.
    """
    x=np.asarray(logits,dtype=float);d=np.asarray(duration_logits,dtype=float)
    if x.ndim!=2 or min(x.shape)<1 or x.shape[1]<2 or d.ndim!=2 or d.shape[0]!=2 or d.shape[1]<1 or not np.isfinite(x).all() or not np.isfinite(d).all():
        raise ValueError("invalid input")
    T,C=x.shape;D=d.shape[1];d=d-np.logaddexp.reduce(d,axis=1)[:,None]
    pref=np.r_[np.zeros((1,C)),x.cumsum(0)]
    z=np.full((T+1,T+1),-np.inf);z[0,0]=0.
    for t in range(1,T+1):
        for dur in range(1,min(t,D)+1):
            p=(pref[t]-pref[t-dur])/dur;p-=np.logaddexp.reduce(p)
            z[t]=np.logaddexp(z[t],z[t-dur]+p[0]+d[0,dur-1])
            z[t,1:]=np.logaddexp(z[t,1:],z[t-dur,:-1]+np.logaddexp.reduce(p[1:])+d[1,dur-1])
    return z[T]-np.logaddexp.reduce(z[T])
