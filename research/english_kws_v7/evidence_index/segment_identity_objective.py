"""Differentiable exact reference likelihood on supplied segment potentials."""
import torch

def _safe_lse(x,dim):
    finite=torch.isfinite(x).any(dim=dim,keepdim=True)
    z=torch.logsumexp(torch.where(finite,x,torch.zeros_like(x)),dim=dim)
    return z.masked_fill(~finite.squeeze(dim),-torch.inf)

def segment_nll(scores,lengths,labels,label_lengths):
    """Scores [T,D,B,C], blank=0, positive segment lengths, full partition.

    A blank segment emits no label. Nonblank segments emit one label even if
    adjacent equal labels. Invalid duration/end combinations are ignored.
    """
    if scores.ndim!=4 or scores.shape[-1]<2 or min(scores.shape)<1 or not torch.isfinite(scores).all():
        raise ValueError("invalid segment potentials")
    T,D,B,C=scores.shape
    if lengths.shape!=(B,) or labels.ndim!=2 or labels.shape[0]!=B or label_lengths.shape!=(B,) or any(x.dtype!=torch.long for x in (lengths,labels,label_lengths)):
        raise ValueError("invalid label shape")
    K=labels.shape[1];mask=torch.arange(K,device=scores.device)[None,:]<label_lengths[:,None]
    if not ((lengths>=1)&(lengths<=T)&(label_lengths>=0)&(label_lengths<=K)&(label_lengths<=lengths)).all() or not ((labels[mask]>0)&(labels[mask]<C)).all():raise ValueError("invalid reference")
    dp=[torch.cat([scores.new_zeros((B,1)),scores.new_full((B,K),-torch.inf)],1)]
    z=[scores.new_zeros(B)]
    all_labels=torch.logsumexp(scores,-1);safe=labels.clamp(0,C-1)
    for t in range(1,T+1):
        k=min(t,D);prev=torch.stack(dp[t-k:t][::-1]);q=scores[t-1,:k]
        stay=prev+q[:,:,0,None]
        emit=prev[:,:,:-1]+q.gather(-1,safe[None].expand(k,-1,-1))
        emit=emit.masked_fill(~mask[None],-torch.inf)
        emit=torch.cat([scores.new_full((k,B,1),-torch.inf),emit],2)
        dp.append(_safe_lse(torch.cat([stay,emit],0),0))
        z.append(torch.logsumexp(torch.stack(z[t-k:t][::-1])+all_labels[t-1,:k],0))
    ix=torch.arange(B,device=scores.device)
    return torch.stack(z)[lengths,ix]-torch.stack(dp)[lengths,ix,label_lengths]

def pooled_deltas(frame_logits,max_duration):
    """Compute means of frame scores, [T,D,B,C]."""
    if frame_logits.ndim!=3 or min(frame_logits.shape)<1 or type(max_duration)!=int or max_duration<1 or not torch.isfinite(frame_logits).all():raise ValueError("invalid frame scores")
    T,B,C=frame_logits.shape;D=max_duration
    prefix=torch.cat([frame_logits.new_zeros((1,B,C)),frame_logits.cumsum(0)],0)
    ends=torch.arange(1,T+1,device=frame_logits.device)[:,None];dur=torch.arange(1,D+1,device=frame_logits.device)[None,:];starts=(ends-dur).clamp_min(0)
    return (prefix[ends[:,0]][:,None]-prefix[starts])/dur[:,:,None,None]
