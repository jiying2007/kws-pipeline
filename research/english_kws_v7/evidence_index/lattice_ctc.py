"""Sparse weighted-target CTC lattice for anonymous teacher units.

Each ordered target position has a small set of permitted labels and weights.
A weight is counted once when that label is emitted, not every held frame.
This is not a wake detector or a source admission mechanism.
"""
from __future__ import annotations
import itertools
import numpy as np


def run_distributions(scores,k=4):
    """Pool fixed top-k rank posteriors within runs of the hard nearest label."""
    from acoustic_units import rank_posteriors
    p=rank_posteriors(scores,k)
    hard=np.argmax(p,axis=1)
    bounds=np.r_[0,np.flatnonzero(hard[1:]!=hard[:-1])+1,len(hard)]
    ids=[];weights=[]
    for a,b in zip(bounds[:-1],bounds[1:]):
        mean=p[a:b].mean(0);top=np.argsort(-mean,kind="stable")[:k]
        z=mean[top];valid=z>0
        # All frame posteriors contain exactly k entries; mean retains >=k.
        if not valid.all():raise ValueError("insufficient positive support")
        ids.append(top+1);weights.append(z/z.sum())
    return np.stack(ids).astype(np.int64),np.stack(weights).astype(np.float32),hard[bounds[:-1]]+1


def exhaustive_probability(probabilities,ids,weights):
    """Tiny independent brute-force oracle; guard exponential work."""
    p=np.asarray(probabilities,dtype=np.float64);ids=np.asarray(ids);w=np.asarray(weights,dtype=np.float64)
    if p.ndim!=2 or p.shape[1]**p.shape[0]>100000 or ids.ndim!=2 or ids.shape!=w.shape or not len(ids):
        raise ValueError("oracle expects tiny valid lattice")
    if not np.isfinite(p).all() or not np.isfinite(w).all() or np.any(p<0) or not np.allclose(p.sum(1),1) or np.any(w<=0) or not np.allclose(w.sum(1),1):
        raise ValueError("bad probability")
    if np.any(ids<=0) or np.any(ids>=p.shape[1]) or any(len(set(row))!=len(row) for row in ids.tolist()):
        raise ValueError("bad support")
    maps=[dict(zip(a.tolist(),b.tolist())) for a,b in zip(ids,w)]
    total=0.
    for path in itertools.product(range(p.shape[1]),repeat=p.shape[0]):
        y=[v for i,v in enumerate(path) if v and (i==0 or v!=path[i-1])]
        if len(y)!=len(ids):continue
        if any(v not in maps[i] for i,v in enumerate(y)):continue
        total+=float(np.prod([p[t,v] for t,v in enumerate(path)])*
                     np.prod([maps[i][v] for i,v in enumerate(y)]))
    return total


def torch_lattice_nll(log_probs,ids,weights):
    """Exact sparse CTC forward recursion; log_probs [T,C], ids/weights [J,S]."""
    import torch
    if log_probs.ndim!=2 or ids.ndim!=2 or ids.shape!=weights.shape or not len(ids) or not len(log_probs):
        raise ValueError("invalid lattice shapes")
    T,C=log_probs.shape;J,S=ids.shape
    if (ids.dtype not in (torch.int32,torch.int64) or torch.any(ids<=0) or torch.any(ids>=C)
            or not torch.isfinite(log_probs).all() or not torch.isfinite(weights).all()
            or torch.any(weights<=0) or not torch.allclose(weights.sum(-1),torch.ones(J,dtype=weights.dtype,device=weights.device),atol=1e-6,rtol=1e-6)):
        raise ValueError("invalid lattice support/probabilities")
    if S>1 and torch.any(torch.sort(ids,dim=1).values[:,1:]==torch.sort(ids,dim=1).values[:,:-1]):
        raise ValueError("duplicate support label")
    if ids.device!=log_probs.device or weights.device!=log_probs.device:
        raise ValueError("device mismatch")
    def safe_lse(x,dim):
        ok=torch.isfinite(x).any(dim=dim,keepdim=True)
        v=torch.logsumexp(torch.where(ok,x,torch.zeros_like(x)),dim)
        return torch.where(ok.squeeze(dim),v,torch.full_like(v,float("-inf")))
    neg=log_probs.new_full((1,),float("-inf"))
    B=torch.cat([log_probs.new_zeros((1,)),neg.expand(J)])
    N=neg.expand(J,S)
    logw=weights.detach().to(log_probs.dtype).log()
    different=(ids[:-1,:,None]!=ids[1:,None,:]) if J>1 else None
    for frame in log_probs:
        # Blank after j completed labels, or remain in preceding blank.
        NB=torch.cat([neg,safe_lse(N,1)])
        Bnew=safe_lse(torch.stack([B,NB]),0)+frame[0]
        # Enter current target from blank j or a *different* preceding label.
        if J>1:
            shifted=safe_lse(torch.where(different,N[:-1,:,None].expand(-1,-1,S),neg),1)
            shifted=torch.cat([neg.expand(1,S),shifted],0)
        else:shifted=neg.expand(1,S)
        entry=safe_lse(torch.stack([B[:-1,None].expand(-1,S),shifted]),0)+logw
        Nnew=safe_lse(torch.stack([N,entry]),0)+frame[ids]
        B,N=Bnew,Nnew
    z=safe_lse(torch.cat([B[-1:],N[-1]]),0)
    if not torch.isfinite(z):
        raise ValueError("no valid CTC lattice path")
    return -z


def self_test():
    import torch
    from torch.nn import functional as F
    x=torch.tensor([[.15,.60,.25],[.5,.2,.3],[.25,.4,.35]],dtype=torch.float64)
    ids=torch.tensor([[1,2],[1,2]])
    weights=torch.tensor([[.7,.3],[.4,.6]],dtype=torch.float64,requires_grad=True)
    lp=x.log().requires_grad_()
    a=torch_lattice_nll(lp,ids,weights);b=-np.log(exhaustive_probability(x.numpy(),ids.numpy(),weights.detach().numpy()))
    if abs(float(a.detach())-b)>1e-10:raise ValueError("oracle mismatch")
    a.backward()
    if not torch.isfinite(lp.grad).all() or weights.grad is not None:raise ValueError("bad gradient contract")
    hard=torch.tensor([[1],[1]])
    l=x.log().requires_grad_();a=torch_lattice_nll(l,hard,torch.ones(2,1,dtype=l.dtype))
    b=F.ctc_loss(l[:,None,:],hard[:,0],torch.tensor([3]),torch.tensor([2]),reduction="sum")
    if not torch.allclose(a,b,atol=1e-10):raise ValueError("hard CTC parity failed")
    ga=torch.autograd.grad(a,l,retain_graph=True)[0];gb=torch.autograd.grad(b,l)[0]
    # Compare gradients after log-softmax (CTC backend defines normalized logprob gradient).
    if not torch.allclose(ga-ga.sum(-1,keepdim=True)*x,gb-gb.sum(-1,keepdim=True)*x,atol=1e-10):
        raise ValueError("hard CTC logit gradient parity failed")
    try:
        torch_lattice_nll(x[:2].log(),hard,torch.ones(2,1,dtype=x.dtype))
    except ValueError as exc:
        if str(exc)!="no valid CTC lattice path":raise
    else:
        raise ValueError("impossible repeated label path accepted")
    return True


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--self-test",action="store_true",required=True)
    p.parse_args()
    print("PASS" if self_test() else "FAIL")
