"""Utterance-level nonblank occupancy prior, not frame-level phonetic truth."""
import torch
import torch.nn.functional as F
def occupancy_loss(logp,lengths,target_lengths):
    if logp.ndim!=3 or len(logp)!=len(lengths)or len(lengths)!=len(target_lengths)or torch.any(lengths<=0)or torch.any(target_lengths<=0)or torch.any(target_lengths>lengths):raise ValueError('invalid lengths')
    mask=torch.arange(logp.shape[1],device=logp.device)[None,:]<lengths[:,None]
    pred=((1-logp[:,:,0].exp())*mask).sum(1)/lengths
    prior=(2*target_lengths/lengths).clamp(max=.6)
    return F.binary_cross_entropy(pred.clamp(1e-6,1-1e-6),prior),pred.mean(),prior.mean()
