"""Exact duration-marginalized reference likelihood and open segment Viterbi.

Distinct from CTC: each nonblank segment emits a token, even if adjacent
tokens are equal; blank segments emit no token. Every frame is covered.
Conditional on observed T, fixed uniform duration weights are normalized
across all partitions. Segment class probability comes from mean logits.
"""
import math
import numpy as np
import torch

def segment_scores(logits,max_duration=12):
    """(T,D,B,C) log scores for segments ending at t+1 and duration d+1."""
    if logits.ndim!=3 or min(logits.shape)<1 or logits.shape[-1]<2 or not isinstance(max_duration,int) or max_duration<1 or not torch.isfinite(logits).all():
        raise ValueError('invalid logits or duration')
    T,B,C=logits.shape;D=min(T,max_duration)
    prefix=torch.cat([logits.new_zeros((1,B,C)),logits.cumsum(0)],0)
    ends=torch.arange(1,T+1,device=logits.device)[:,None];dur=torch.arange(1,D+1,device=logits.device)[None,:];starts=(ends-dur).clamp_min(0)
    pooled=(prefix[ends[:,0]][:,None]-prefix[starts])/dur[:,:,None,None]
    return pooled.log_softmax(-1)-math.log(max_duration)

def length_partition(T,D):
    """Log mass of all length partitions, uniform discrete duration prior."""
    if not isinstance(T,int) or not isinstance(D,int) or T<0 or D<1:raise ValueError('invalid length')
    a=[0.]
    for t in range(1,T+1):a.append(float(np.logaddexp.reduce(a[max(0,t-D):t]))-math.log(D))
    return a

def segmental_nll(logits,lengths,labels,label_lengths,max_duration=12):
    """Exact negative conditional probability of reference token sequence.

    logits shape T,B,C, blank=0; labels B,K padded by zero outside valid
    lengths. Blank may be used before, between or after labels. Repeats
    remain two separate segments and need not have an intervening blank.
    """
    T,B,C=logits.shape
    if lengths.shape!=(B,) or labels.ndim!=2 or labels.shape[0]!=B or label_lengths.shape!=(B,) or labels.shape[1]<1 or lengths.dtype!=torch.long or labels.dtype!=torch.long or label_lengths.dtype!=torch.long:
        raise ValueError('invalid sequence shape')
    K=labels.shape[1];mask=torch.arange(K,device=logits.device)[None,:]<label_lengths[:,None]
    if not ((lengths>=1)&(lengths<=T)&(label_lengths>=1)&(label_lengths<=K)&(label_lengths<=lengths)).all() or not ((labels[mask]>0)&(labels[mask]<C)).all():
        raise ValueError('unreachable/invalid reference')
    scores=segment_scores(logits,max_duration);D=scores.shape[1];neg=-1e30
    dp=[torch.cat((logits.new_zeros((B,1)),logits.new_full((B,K),neg)),1)]
    safe=labels.clamp(0,C-1)
    for t in range(1,T+1):
        k=min(t,D);prev=torch.stack(dp[t-k:t][::-1],0);s=scores[t-1,:k]
        stay=prev+s[:,:,0,None]
        emit=prev[:,:,:-1]+s.gather(-1,safe[None].expand(k,-1,-1))
        emit=emit.masked_fill(~mask[None],neg)
        trans=torch.cat((logits.new_full((k,B,1),neg),emit),2)
        dp.append(torch.logsumexp(torch.logaddexp(stay,trans),0))
    dp_all=torch.stack(dp);val=dp_all[lengths,torch.arange(B,device=logits.device),label_lengths]
    norm=logits.new_tensor(length_partition(T,max_duration))[lengths]
    return norm-val

def segmental_viterbi(logits,max_duration=12):
    """Open best segment path, no lexicon, not exact summed sequence MAP."""
    x=np.asarray(logits,dtype=np.float64)
    if x.ndim!=2 or min(x.shape)<1 or x.shape[1]<2 or not np.isfinite(x).all() or not isinstance(max_duration,int) or max_duration<1:raise ValueError('invalid sequence')
    T,C=x.shape;prefix=np.r_[np.zeros((1,C)),x.cumsum(0)];best=np.full(T+1,-np.inf);best[0]=0.;back=[]
    for t in range(1,T+1):
        ds=np.arange(1,min(t,max_duration)+1);scores=(prefix[t]-prefix[t-ds])/ds[:,None];scores=scores-np.logaddexp.reduce(scores,axis=1)[:,None]-math.log(max_duration)
        labels=scores.argmax(1);vals=best[t-ds]+scores[np.arange(len(ds)),labels];j=int(vals.argmax());best[t]=vals[j];back.append((int(ds[j]),int(labels[j])))
    t=T;out=[];segments=[]
    while t:
        d,c=back[t-1];segments.append((t-d,t,c))
        if c:out.append(c)
        t-=d
    return out[::-1],float(best[T]-length_partition(T,max_duration)[T]),segments[::-1]

def segmental_prefix_beam(logits,max_duration=12,beam=32):
    """Zero-order open prefix beam over complete variable-duration segments.

    Paths with the same emitted prefix are merged at the same frame endpoint.
    Blank emits nothing; adjacent equal nonblank segments each emit one token.
    Pruned prefix mass is not recovered, so scores are lower bounds on exact
    probabilities. No dictionary, target list, or language model.
    """
    x=np.asarray(logits,dtype=np.float64)
    if x.ndim!=2 or min(x.shape)<1 or x.shape[1]<2 or not np.isfinite(x).all() or not isinstance(max_duration,int) or max_duration<1 or not isinstance(beam,int) or beam<1:raise ValueError('invalid beam input')
    T,C=x.shape;pref=np.r_[np.zeros((1,C)),x.cumsum(0)];ends=[{():0.}];ld=math.log(max_duration)
    def add(a,b):
        if a==-math.inf:return b
        if b>a:a,b=b,a
        return a+math.log1p(math.exp(b-a))
    for t in range(1,T+1):
        nxt={}
        for d in range(1,min(t,max_duration)+1):
            ll=(pref[t]-pref[t-d])/d;ll=(ll-np.logaddexp.reduce(ll)-ld).tolist()
            for seq,s in ends[t-d].items():
                nxt[seq]=add(nxt.get(seq,-math.inf),s+ll[0])
                for i in range(1,C):
                    key=seq+(i,);nxt[key]=add(nxt.get(key,-math.inf),s+ll[i])
        ends.append(dict(sorted(nxt.items(),key=lambda q:(-q[1],q[0]))[:beam]))
    z=length_partition(T,max_duration)[T]
    return [(seq,val-z) for seq,val in ends[-1].items()]
