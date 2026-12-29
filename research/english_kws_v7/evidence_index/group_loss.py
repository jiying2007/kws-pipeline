"""Masked soft grouped supervision. Inactive place/voice cannot train an auxiliary head."""
import torch
GROUPS=((0,9),(9,12),(12,15),(15,20),(20,22))
def active_masks(y,mask):
 if y.ndim!=3 or y.shape[-1]!=22 or mask.shape!=y.shape[:2] or mask.dtype!=torch.bool:raise ValueError('shape')
 z=y[mask]
 if len(z) and (not torch.isfinite(z).all() or (z<0).any() or (z>1).any() or any((z[:,a:b].sum(-1)-1).abs().max()>1e-5 for a,b in GROUPS)):raise ValueError('invalid group distribution')
 conf,manner=y[...,:9].max(-1);valid=mask&(conf>=.5)
 return (valid,valid&(manner==8),valid&(manner==8),valid&(manner>0)&(manner<8),valid&(manner>0))
def group_loss(logits,y,mask):
 if logits.shape!=y.shape:raise ValueError('logit shape')
 masks=active_masks(y,mask);terms=[];counts=[]
 for (a,b),valid in zip(GROUPS,masks):
  n=int(valid.sum());counts.append(n)
  if n:
   l=logits[...,a:b][valid].log_softmax(-1);target=y[...,a:b][valid]
   terms.append(-(target*l).sum(-1).mean())
 return torch.stack(terms).mean() if terms else logits.sum()*0.,counts
