"""Four exact mutually exclusive CTC hypotheses; research on known phrases.
Caller supplies independent acoustic label support and causal features.
No word-level or device acceptance implied by this loss.
"""
import torch
import torch.nn.functional as F

def four_path_loss(logp, lengths, paths, roles):
    if logp.ndim!=3 or len(paths)!=len(logp) or len(lengths)!=len(logp) or len(roles)!=len(logp):
        raise ValueError('shape mismatch')
    if lengths.dtype!=torch.long or roles.dtype!=torch.long or torch.any(lengths<=0) or torch.any(lengths>logp.shape[1]) or torch.any(roles<0) or torch.any(roles>=4):
        raise ValueError('invalid length or role')
    if any(len(p)!=4 or len(set(map(tuple,p)))!=4 for p in paths):
        raise ValueError('four unique paths required')
    seq=[tuple(q) for a in paths for q in a]
    if any(not q or any(type(x)is not int or not 0<x<logp.shape[2] for x in q) for q in seq):
        raise ValueError('invalid nonblank token')
    tl=torch.tensor([len(q)for q in seq],device=lengths.device)
    tgt=torch.tensor([x for q in seq for x in q],device=logp.device)
    ce=F.ctc_loss(logp.repeat_interleave(4,dim=0).transpose(0,1),tgt,lengths.repeat_interleave(4),tl,blank=0,reduction='none',zero_infinity=False).reshape(-1,4)
    if not torch.isfinite(ce).all():raise ValueError('unreachable CTC path')
    ii=torch.arange(len(roles),device=roles.device)
    true=ce[ii,roles];den=tl.reshape(-1,4)[ii,roles]
    return (true/den).mean(),F.cross_entropy(-ce,roles),(-ce).argmax(1)
