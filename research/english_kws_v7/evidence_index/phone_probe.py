"""Reusable offline frozen acoustic-feature phone readout (not a wake model)."""
from __future__ import annotations

def build_head(width,classes,hidden=None):
    from torch import nn
    if any(type(x) is not int or x<1 for x in (width,classes)) or classes<2 or (hidden is not None and (type(hidden) is not int or hidden<1)):raise ValueError("invalid readout shape")
    return nn.Linear(width,classes) if hidden is None else nn.Sequential(nn.Linear(width,hidden),nn.ReLU(),nn.Linear(hidden,classes))

def pack_features(arrays):
    import torch
    if not arrays:raise ValueError("empty feature roster")
    x=[torch.as_tensor(a,dtype=torch.float32) for a in arrays]
    if any(a.ndim!=2 for a in x):raise ValueError('invalid frames')
    D=x[0].shape[-1]
    if D<1 or any(a.ndim!=2 or min(a.shape)<1 or a.shape[1]!=D or not torch.isfinite(a).all() for a in x):raise ValueError("invalid frames")
    lengths=torch.tensor([len(a) for a in x],dtype=torch.long)
    out=torch.zeros(len(x),int(lengths.max()),D)
    for j,a in enumerate(x):out[j,:len(a)]=a
    return out,lengths

def ctc_nll(logits,lengths,targets):
    """Complete-target losses in [B,T,C] logits; target IDs exclude blank 0."""
    import torch
    from torch.nn import functional as F
    if logits.ndim!=3 or len(targets)!=logits.shape[0] or lengths.shape!=(logits.shape[0],) or lengths.dtype not in (torch.int32,torch.int64):raise ValueError("bad tensor shapes")
    B,T,C=logits.shape
    if min(B,T,C)<1 or torch.any(lengths<1) or torch.any(lengths>T) or not torch.isfinite(logits).all():raise ValueError("invalid length or logits")
    for s,l in zip(targets,lengths.tolist()):
        if not s or any(type(i) is not int or not 0<i<C for i in s):raise ValueError("invalid target")
        if len(s)+sum(a==b for a,b in zip(s,s[1:]))>l:raise ValueError("infeasible target")
    t=torch.tensor([i for s in targets for i in s],dtype=torch.long,device=logits.device);n=torch.tensor([len(s) for s in targets],dtype=torch.long)
    return F.ctc_loss(logits.log_softmax(-1).transpose(0,1),t,lengths,n,blank=0,reduction='none',zero_infinity=False)
