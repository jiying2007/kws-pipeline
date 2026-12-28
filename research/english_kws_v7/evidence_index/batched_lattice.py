"""Batched exact weighted-label CTC, with variable input and lattice lengths."""
from __future__ import annotations

def batch_lattice_nll(log_probs, ids, weights, input_lengths, target_lengths):
    """Return per-utterance NLL, [B,T,C] and [B,J,S]; padded target slots ignored.

    Weights are fixed priors, not calibrated probabilities to be imitated.
    Gradients flow to student log probabilities only. No contribution from
    padded frames or target slots. Raise when any real path is impossible.
    """
    import torch
    if log_probs.ndim!=3 or ids.ndim!=3 or weights.shape!=ids.shape:
        raise ValueError("invalid ranks or shapes")
    B,T,C=log_probs.shape; b,J,S=ids.shape
    if B!=b or min(B,T,J,S)<1 or input_lengths.shape!=(B,) or target_lengths.shape!=(B,):
        raise ValueError("invalid batch dimensions")
    if any(x.device!=log_probs.device for x in (ids,weights,input_lengths,target_lengths)):
        raise ValueError("device mismatch")
    if any(x.dtype not in (torch.int32,torch.int64) for x in (ids,input_lengths,target_lengths)):
        raise ValueError("integer index/length required")
    if torch.any(input_lengths<1) or torch.any(input_lengths>T) or torch.any(target_lengths<1) or torch.any(target_lengths>J):
        raise ValueError("invalid lengths")
    real=torch.arange(J,device=ids.device)[None,:]<target_lengths[:,None]
    active=torch.arange(T,device=ids.device)[None,:]<input_lengths[:,None]
    ri=ids[real];rw=weights[real]
    if torch.any(ri<=0) or torch.any(ri>=C) or not torch.isfinite(log_probs[active]).all() or not torch.isfinite(rw).all() or torch.any(rw<=0):
        raise ValueError("invalid real support or probabilities")
    if not torch.allclose(rw.sum(-1),torch.ones_like(rw[:,0]),atol=1e-6,rtol=1e-6):
        raise ValueError("invalid real weights")
    sorted_ids=torch.sort(ri,dim=-1).values
    if S>1 and torch.any(sorted_ids[:,1:]==sorted_ids[:,:-1]):
        raise ValueError("duplicate support label")
    # Sanitize ignored padding before gather/log to prevent invalid values or NaN gradients.
    ids=torch.where(real[:,:,None],ids,torch.ones_like(ids)).long()
    logw=torch.where(real[:,:,None],weights.detach(),torch.ones_like(weights)).to(log_probs.dtype).log()
    lp=torch.where(active[:,:,None],log_probs,torch.zeros_like(log_probs))
    def lse(x,dim):
        ok=torch.isfinite(x).any(dim=dim,keepdim=True)
        v=torch.logsumexp(torch.where(ok,x,torch.zeros_like(x)),dim)
        return torch.where(ok.squeeze(dim),v,torch.full_like(v,float("-inf")))
    neg=lp.new_full((),float("-inf"))
    blank=lp.new_full((B,J+1),float("-inf"));blank[:,0]=0
    nonblank=lp.new_full((B,J,S),float("-inf"))
    diff=ids[:,:-1,:,None]!=ids[:,1:,None,:]
    batch=torch.arange(B,device=ids.device)
    for t in range(T):
        frame=lp[:,t,:]
        nb=torch.cat([neg.expand(B,1),lse(nonblank,2)],1)
        bn=lse(torch.stack([blank,nb]),0)+frame[:,0,None]
        shifted=lse(torch.where(diff,nonblank[:,:-1,:,None],neg),2)
        shifted=torch.cat([neg.expand(B,1,S),shifted],1)
        entry=lse(torch.stack([blank[:,:-1,None].expand(-1,-1,S),shifted]),0)+logw
        nn=lse(torch.stack([nonblank,entry]),0)+frame.gather(1,ids.reshape(B,-1)).reshape(B,J,S)
        nn=torch.where(real[:,:,None],nn,neg)
        # Freeze dynamic states after each utterance's own last frame.
        blank=torch.where(active[:,t,None],bn,blank)
        nonblank=torch.where(active[:,t,None,None],nn,nonblank)
    z=lse(torch.cat([blank[batch,target_lengths][:,None],nonblank[batch,target_lengths-1,:]],1),1)
    if not torch.isfinite(z).all():raise ValueError("no valid CTC lattice path")
    return -z

def make_batch(lattices,device=None):
    import torch
    if not lattices:raise ValueError("empty batch")
    j=max(len(a) for a,b in lattices);s=lattices[0][0].shape[1]
    a=torch.zeros((len(lattices),j,s),dtype=torch.long,device=device)
    w=torch.zeros((len(lattices),j,s),dtype=torch.float32,device=device)
    lens=[]
    for i,(x,y) in enumerate(lattices):
        if x.shape!=y.shape or x.ndim!=2 or x.shape[1]!=s or not len(x):raise ValueError("bad lattice")
        a[i,:len(x)]=torch.as_tensor(x,device=device);w[i,:len(x)]=torch.as_tensor(y,device=device);lens.append(len(x))
    return a,w,torch.tensor(lens,dtype=torch.long,device=device)
