"""Framewise exact Bernoulli mass + weighted conditional identity decomposition."""
import torch
def split(p):
    m=torch.logsumexp(p[...,1:],dim=-1,keepdim=True)
    return torch.cat((p[...,:1],m),dim=-1),p[...,1:]-m
def components(t,s):
    tm,ti=split(t);sm,si=split(s)
    mass=(tm.exp()*(tm-sm)).sum(-1)
    identity=tm[...,1].exp()*(ti.exp()*(ti-si)).sum(-1)
    return mass,identity
def reduce_factor(t,s,mask,mode):
    m,i=components(t,s)
    if not mask.any():return s.sum()*0.
    if mode=='mass':return m[mask].mean()
    if mode=='identity':return i[mask].mean()
    if mode=='joint':return (m+i)[mask].mean()
    raise ValueError('unknown mode')
