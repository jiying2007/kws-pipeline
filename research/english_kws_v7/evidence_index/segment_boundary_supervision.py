"""Boundary-constrained positive graph partition; causal scores unchanged.

Start bags supervise only numerator; all legal segments still compete in
denominator. The optional positive-bag logistic loss is log-mean-exp over
legal edges, not a tuned threshold. No evaluation labels are used in decoding.
"""
import numpy as np
from ordered_segment_graph import graph_partition

def boundary_masks(scores, events, starts):
    z=np.asarray(scores,float)
    if z.ndim!=3 or len(events)!=len(starts) or not events:raise ValueError('invalid boundary bags')
    T,W,R=z.shape; ages=np.arange(W); masks=[]
    last=-1
    for (role,ends),ss in zip(events,starts):
        e=np.asarray(ends);s=np.asarray(ss)
        if not 0<=role<R or e.ndim!=1 or s.ndim!=1 or not len(e) or not len(s) or not np.issubdtype(e.dtype,np.integer) or not np.issubdtype(s.dtype,np.integer) or np.any(e<0) or np.any(e>=T) or np.any(s<0) or np.any(s>=T) or np.any(np.diff(e)<=0) or np.any(np.diff(s)<=0) or e[0]<=last:raise ValueError('invalid ordered endpoint/start bags')
        last=e[-1]
        mask=np.zeros(z.shape,bool)
        mask[e,:,role]=np.isin(e[:,None]-ages[None,:],s)
        mask &= np.isfinite(z)
        if not mask.any():raise ValueError('no legal edge in boundary bag')
        masks.append(mask)
    return masks

def boundary_graph_loss(scores,events,starts):
    z=np.asarray(scores,float);m=boundary_masks(z,events,starts);legal=np.logical_or.reduce(m)
    a,g=graph_partition(z);b,h=graph_partition(np.where(legal,z,-np.inf),events)
    return (a-b)/len(z),(g-h)/len(z)

def positive_boundary_loss(scores,events,starts):
    z=np.asarray(scores,float);masks=boundary_masks(z,events,starts)
    loss=0.;grad=np.zeros_like(z)
    for m in masks:
        v=z[m];maxv=v.max();p=np.exp(v-maxv);lme=maxv+np.log(p.mean())
        loss+=np.logaddexp(0,-lme)
        grad[m]-=p/p.sum()*np.exp(-np.logaddexp(0,lme))
    return float(loss/len(masks)),grad/len(masks)
