"""Matched single/dual/joint event distillation on exact four-bucket partitions."""
import torch

def safe_ce(p,y):
    # All structural zeros have zero teacher mass; a positive teacher mass
    # requires positive reachable student mass.
    if torch.any((y>0)&(p<=0)):raise ValueError('inconsistent or underflowed support')
    return -(y*torch.where(p>0,p,torch.ones_like(p)).log()).sum(-1)

def event_loss(z,y,which,mode,positive_at):
    if z.ndim!=2 or z.shape[1]!=4 or y.shape!=z.shape or z.device!=y.device or len(which)!=len(z) or not len(z):
        raise ValueError('invalid paired teacher/student tensors')
    if mode not in ('single','dual','joint') or not 0<=positive_at<=1:
        raise ValueError('invalid objective or balance cutoff')
    for q in (z,y):
        if not torch.isfinite(q).all() or torch.any(q<0) or torch.any((q.sum(1)-1).abs()>1e-9):
            raise ValueError('invalid event partition')
    pick=torch.as_tensor(which,device=z.device)
    if pick.is_floating_point() or torch.any((pick<0)|(pick>1)):raise ValueError('invalid designated query')
    i=torch.arange(len(pick),device=z.device)
    marg=lambda q:torch.stack((q[:,1]+q[:,3],q[:,2]+q[:,3]),1)
    omit=lambda q:torch.stack((q[:,0]+q[:,2],q[:,0]+q[:,1]),1)
    a,b=marg(z),marg(y);truth=b[i,pick]
    pair=torch.stack((a,omit(z)),-1);target=torch.stack((b,omit(y)),-1)
    if mode=='single':v=safe_ce(pair[i,pick],target[i,pick])
    elif mode=='dual':v=safe_ce(pair,target).mean(1)
    else:v=.5*safe_ce(z,y)
    terms=[]
    for flag in (False,True):
        keep=(truth>=positive_at)==flag
        if keep.any():terms.append(v[keep].mean())
    return torch.stack(terms).mean()
