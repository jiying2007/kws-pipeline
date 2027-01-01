"""Layer-6 distillation contract. Fixed student release mapping, historical pair
relations; offline teacher context is not causal. Train-only projection."""
import numpy as np,torch
from torch.nn import functional as F
LAGS=(1,2,4,8)
def clock_indices(teacher_count,student_count,samples):
    centers=200+320*np.arange(teacher_count);release=((centers+640+159)//160)*160
    ix=release//160-1
    valid=(centers>=3200)&(centers<samples-3200)&(ix>=0)&(ix<student_count)&(release>=centers+200)
    return ix.astype(np.int64),valid
def point(h,t,valid):
    s=F.normalize(h,dim=-1);v=(s*t).sum(-1);return (1-v[valid]).mean() if valid.any()else h.sum()*0
def relation(h,t,valid):
    s=F.normalize(h,dim=-1);loss=[];count=0
    for lag in LAGS:
        if h.shape[1]<=lag:continue
        keep=valid[:,lag:]&valid[:,:-lag]
        if keep.any():
            a=(s[:,lag:]*s[:,:-lag]).sum(-1);b=(t[:,lag:]*t[:,:-lag]).sum(-1)
            loss.append(((a-b)[keep]**2).sum());count+=int(keep.sum())
    return sum(loss)/count if count else h.sum()*0
