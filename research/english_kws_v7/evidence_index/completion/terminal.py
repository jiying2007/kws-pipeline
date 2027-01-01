"""Exact terminal-slot ordered-path mass, no future or additional trainable parameters.
Bounded terminal bins are diagnostics of learned affinity paths, not phone timestamps."""
import torch
from torch.nn import functional as F
def terminal(e,valid,lengths):
    if e.ndim!=3 or valid.shape!=(e.shape[0],e.shape[2]) or lengths.shape!=(e.shape[0],):raise ValueError('shape')
    if (lengths<1).any()or(lengths>e.shape[1]).any()or(valid.sum(1)<lengths).any():raise ValueError('path geometry')
    n=torch.full_like(e[:,0,:],float('-inf'));d=torch.where(valid,e[:,0,:],n)
    for j in range(1,e.shape[1]):
        prev=torch.cat([n[:,:1],torch.logcumsumexp(d,dim=1)[:,:-1]],1)
        nxt=torch.where(valid,e[:,j,:]+prev,n)
        d=torch.where((lengths>j)[:,None],nxt,d)
    return d
def partition_bins(d,valid,k):
    if not 1<=k<d.shape[1]:raise ValueError('bin')
    n=torch.full_like(d,float('-inf'));idx=torch.arange(d.shape[1],device=d.device)[None,:]
    recent=valid&(idx>=d.shape[1]-k);stale=valid&~recent
    a=torch.logsumexp(torch.where(recent,d,n),1);b=torch.logsumexp(torch.where(stale,d,n),1);t=torch.logsumexp(d,1)
    if not torch.isfinite(t).all():raise ValueError('nonfinite total')
    if float((torch.logaddexp(a,b)-t).abs().max())>2e-5:raise ValueError('mass conservation')
    return t,a,b
def affinities(h,x,valid,q,lengths):
    live=torch.arange(q.shape[1],device=q.device)[None,:]<lengths[:,None]
    p=h.phone(q);v=h.qproj(p+F.relu(h.text(p.transpose(1,2)).transpose(1,2)))
    a=F.normalize(h.acoustic(x),dim=-1);b=F.normalize(v,dim=-1)
    e=torch.bmm(b,a.transpose(1,2))*F.softplus(h.scale)+h.bias(v)
    maxs=e.masked_fill(~valid[:,None,:],-1e4).max(-1).values
    av=(maxs*live).sum(1)/lengths;mn=maxs.masked_fill(~live,1e4).min(1).values
    return e[:,:int(lengths.max())],av,mn,lengths.float()/q.shape[1]
def diagnostics(h,x,valid,q,lengths,bins=(4,16,32)):
    ep,av,mn,l=affinities(h,x,valid,q,lengths)
    d=terminal(ep,valid,lengths);u=terminal(torch.zeros_like(ep),valid,lengths)
    total=torch.logsumexp(d,1);null=torch.logsumexp(u,1)
    z=(total-null)/lengths;old=h.out(torch.stack([z,av,mn,l],1))[:,0]
    out={'old':old,'evidence':z,'max_avg':av,'max_weakest':mn}
    for k in bins:
        t,re,st=partition_bins(d,valid,k);nt,nre,nst=partition_bins(u,valid,k)
        if not torch.isfinite(nre).all():raise ValueError('recent null absent')
        rp=torch.exp(re-t);np0=torch.exp(nre-nt);zr=(re-nre)/lengths
        # Stale can be impossible for padded early windows; use finite sentinel only in outputs.
        zs=torch.where(torch.isfinite(nst),(st-nst)/lengths,torch.full_like(z,-1e6))
        out[f'recent_mass_{k}']=rp;out[f'null_mass_{k}']=np0;out[f'joint_recent_{k}']=zr;out[f'joint_stale_{k}']=zs
        out[f'recent_score_{k}']=h.out(torch.stack([zr,av,mn,l],1))[:,0]
        out[f'terminal_penalty_{k}']=old+(re-t)-(nre-nt)
    return out
