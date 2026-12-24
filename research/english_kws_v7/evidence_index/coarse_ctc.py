"""Exact ordered manner-run objective: delete blank then merge equal classes.

A deterministic coarser language of phone paths. This is auxiliary only;
fine phone CTC remains necessary to distinguish same-manner/repeated phones.
"""
from __future__ import annotations
import torch

def collapse_runs(seq):
    return [x for i,x in enumerate(seq) if i==0 or x!=seq[i-1]]

def project_log_probs(log_probs, mapping, classes):
    if log_probs.ndim!=3 or len(mapping)!=log_probs.shape[-1] or mapping[0]!=0 or not all(type(x)is int and 0<=x<classes for x in mapping) or any(x==0 for x in mapping[1:]):raise ValueError("invalid mapping")
    if not torch.isfinite(log_probs).all():raise ValueError("nonfinite phone logits")
    pieces=[]
    for k in range(classes):
        inds=[i for i,c in enumerate(mapping) if c==k]
        pieces.append(torch.logsumexp(log_probs[...,inds],-1) if inds else torch.full_like(log_probs[...,0],-1e30))
    return torch.stack(pieces,-1)

def run_nll(log_probs,lengths,labels,target_lengths):
    """T,B,C log-probs; labels B,K, canonical adjacent-distinct nonblank runs."""
    if log_probs.ndim!=3 or labels.ndim!=2:raise ValueError("invalid ranks")
    T,B,C=log_probs.shape
    if labels.shape[0]!=B or lengths.shape!=(B,) or target_lengths.shape!=(B,) or labels.shape[1]<1 or any(t.dtype!=torch.long for t in [lengths,labels,target_lengths]):raise ValueError("invalid shapes")
    K=labels.shape[1];cols=torch.arange(K,device=labels.device)[None,:];valid=cols<target_lengths[:,None]
    if not torch.isfinite(log_probs).all() or not ((lengths>0)&(lengths<=T)&(target_lengths>0)&(target_lengths<=K)&(target_lengths<=lengths)).all() or not ((labels[valid]>0)&(labels[valid]<C)).all() or (labels[:,:-1].eq(labels[:,1:])&valid[:,1:]).any():raise ValueError("invalid lengths or target runs")
    # Finite sentinel underflows to zero without -inf/-inf autograd NaNs.
    z=log_probs.new_full((B,1),-1e30);a=torch.cat([torch.zeros_like(z),z.expand(-1,K)],1)
    labels=labels.clamp(0,C-1)
    for t in range(T):
        blank=log_probs[t,:,0:1];phone=log_probs[t].gather(1,labels)
        stay=torch.logaddexp(a[:,1:]+blank,a[:,1:]+phone)
        step=a[:,:-1]+phone
        nxt=torch.cat([a[:,0:1]+blank,torch.logaddexp(stay,step).masked_fill(~valid,-1e30)],1)
        a=torch.where((t<lengths)[:,None],nxt,a)
    return -a.gather(1,target_lengths[:,None]).squeeze(1)
