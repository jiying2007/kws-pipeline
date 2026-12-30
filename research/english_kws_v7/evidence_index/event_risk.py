"""Exact intersection of absolute and relative KWS gates, differentiable training surrogate."""
import torch
import torch.nn.functional as F
def event_evidence(paths,threshold):
    if paths.ndim!=1 or len(paths)<2:raise ValueError('need full query and distinct alternatives')
    return torch.minimum(paths[0]-threshold,paths[0]-paths[1:].max())
def event_loss(paths,threshold,positive,margin=.1,tau=.1):
    if tau<=0 or margin<0:raise ValueError('bad loss configuration')
    e=event_evidence(paths,threshold)
    sign=1 if positive else -1
    return tau*F.softplus((margin-sign*e)/tau)
