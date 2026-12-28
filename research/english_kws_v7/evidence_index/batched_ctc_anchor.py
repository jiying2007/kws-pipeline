"""Differentiable exact batched CTC anchor-subset log mass.

The extra flag records whether the designated reference state was emitted in
an externally chosen frame interval. It does not use or alter the decoder.
"""
from __future__ import annotations
import torch

def batch_anchor_mass(lp,lengths,labels,label_lengths,positions,mask):
    """Return log(total reference path mass), log(anchor-hit subset mass).

    lp[T,B,C] finite log probabilities; labels[B,K] padded with 0; mask[T,B]
    boolean. Positions are zero-based *reference-state indices*, not classes.
    A finite sentinel underflows to zero without NaN autograd on unreachable
    states. Every path is counted exactly once by its hit flag.
    """
    if lp.ndim!=3 or labels.ndim!=2:raise ValueError("invalid tensor ranks")
    T,B,C=lp.shape;K=labels.shape[1];S=2*K+1
    if labels.shape[0]!=B or min(T,B,K,C)<1 or C<2 or lengths.shape!=(B,) or label_lengths.shape!=(B,) or positions.shape!=(B,) or mask.shape!=(T,B) or mask.dtype!=torch.bool or any(z.dtype!=torch.long for z in (lengths,labels,label_lengths,positions)):raise ValueError("invalid shapes or dtype")
    if not torch.isfinite(lp).all() or not ((lengths>0)&(lengths<=T)&(label_lengths>0)&(label_lengths<=K)&(positions>=0)&(positions<label_lengths)).all():raise ValueError("invalid lengths")
    cols=torch.arange(K,device=lp.device)[None,:];valid_l=cols<label_lengths[:,None]
    if not ((labels[valid_l]>0)&(labels[valid_l]<C)).all():raise ValueError("invalid reference labels")
    # CTC/Torch log probs use fp32/fp64; sentinel safe in these dtypes.
    if lp.dtype not in (torch.float32,torch.float64):raise ValueError("fp32/fp64 required")
    steps=torch.arange(T,device=lp.device)[:,None]
    # Earliest/latest legal occurrence of a reference *state*, accounting
    # for mandatory intervening blank frames between identical neighbors.
    repeats=torch.zeros_like(labels)
    repeats[:,1:]=(labels[:,1:]==labels[:,:-1]) & valid_l[:,1:]
    cumulative=repeats.cumsum(1)
    before=cumulative.gather(1,positions[:,None]).squeeze(1)
    total=cumulative.gather(1,(label_lengths-1)[:,None]).squeeze(1)
    earliest=positions+before
    latest=lengths-1-(label_lengths-1-positions)-(total-before)
    if not (lengths>=label_lengths+total).all():raise ValueError("unreachable reference sequence")
    if not (mask & (steps>=earliest[None,:]) & (steps<=latest[None,:])).any(0).all():raise ValueError("unreachable anchor state")
    seq=torch.zeros(B,S,dtype=torch.long,device=lp.device);seq[:,1::2]=labels.clamp(0,C-1)
    sidx=torch.arange(S,device=lp.device)[None,:];valid=sidx<=2*label_lengths[:,None];anch=sidx==(2*positions[:,None]+1)
    skip=torch.zeros_like(valid);skip[:,2:]=(seq[:,2:]!=0)&seq[:,2:].ne(seq[:,:-2])
    neg=lp.new_full((B,1,2),-1e30)
    initial=lp[0].gather(1,seq)
    start=(sidx<=1)&valid
    hit=anch & mask[0,:,None]
    a=torch.stack([initial.masked_fill(~(start&~hit),-1e30),initial.masked_fill(~(start&hit),-1e30)],-1)
    for t in range(1,T):
        prev1=torch.cat([neg,a[:,:-1]],1);prev2=torch.cat([neg.expand(-1,2,-1),a[:,:-2]],1).masked_fill(~skip[:,:,None],-1e30)
        z=torch.logaddexp(torch.logaddexp(a,prev1),prev2)+lp[t].gather(1,seq).unsqueeze(-1)
        hit=anch&mask[t,:,None]
        n0=z[:,:,0].masked_fill(hit,-1e30);n1=torch.where(hit,torch.logaddexp(z[:,:,0],z[:,:,1]),z[:,:,1])
        nxt=torch.stack([n0,n1],-1).masked_fill(~valid[:,:,None],-1e30)
        a=torch.where((t<lengths)[:,None,None],nxt,a)
    ends=torch.stack([2*label_lengths-1,2*label_lengths],1).unsqueeze(-1).expand(-1,-1,2)
    z=torch.logaddexp(a.gather(1,ends)[:,0,:],a.gather(1,ends)[:,1,:])
    return torch.logaddexp(z[:,0],z[:,1]),z[:,1]
