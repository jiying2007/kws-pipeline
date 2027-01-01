"""Differentiable normalized strictly monotone slot pool.
Uniform prior over allowed placements, finite sentinel only for excluded states.
No claim of CTC or calibrated posterior."""
import torch
def partition(emission,allowed,lengths):
    if emission.ndim!=3 or emission.shape!=allowed.shape:raise ValueError('shape')
    B,M,T=emission.shape
    neg=torch.full_like(emission[:,0,:],-1e4);d=torch.where(allowed[:,0,:],emission[:,0,:],neg)
    for j in range(1,M):
        u=torch.cat([neg[:,:1],torch.logcumsumexp(d,dim=1)[:,:-1]],dim=1)
        new=torch.where(allowed[:,j,:],emission[:,j,:]+u,neg)
        d=torch.where((lengths>j)[:,None],new,d)
    return torch.logsumexp(d,dim=1)
def score(logits,ids,allowed,lengths):
    """Average log odds per query position, under one shared placement prior."""
    if logits.ndim!=3 or ids.ndim!=2:raise ValueError('shape')
    logp=logits.log_softmax(-1)
    selected=logp.transpose(1,2).gather(1,ids[:,:,None].expand(-1,-1,logits.shape[1]))
    # stable odds via logits vs logsumexp of all other classes (avoid rounded p=1)
    other=logits[:,None,:,:].expand(-1,ids.shape[1],-1,-1).masked_fill(torch.nn.functional.one_hot(ids,logits.shape[-1])[:,:,None,:].bool(),-1e4)
    odds=logits.transpose(1,2).gather(1,ids[:,:,None].expand(-1,-1,logits.shape[1]))-torch.logsumexp(other,-1)
    norm=partition(torch.zeros_like(odds),allowed,lengths)
    if torch.any(norm< -9000):raise ValueError('no allowed path')
    return (partition(odds,allowed,lengths)-norm)/lengths
