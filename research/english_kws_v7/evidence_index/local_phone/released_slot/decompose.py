"""Frozen candidate-local residual decomposition, no fit or threshold search."""
import numpy as np,torch
from candidate import cube
MODES=('baseline','raw','common_only','relative_only','bounded_relative')
def decompose(a,r):
    # shape [windows, phone, slots]; geometric mean of frame posteriors,
    # NOT a normalized slot posterior. Preserve its original phone mass.
    C=torch.logsumexp(a+r,dim=1,keepdim=True)-torch.logsumexp(a,dim=1,keepdim=True)
    b=.5*torch.tanh(r/.5)
    B=torch.logsumexp(a+b,dim=1,keepdim=True)-torch.logsumexp(a,dim=1,keepdim=True)
    return torch.stack((a,a+r,a+C,a+r-C,a+b-B)),C
@torch.no_grad()
def evaluate(lp,s,d,qs,model,mu,sd):
    k=len(qs[0]); f,_=cube(lp,s,d,[[p]*k for p in range(39)])
    f=torch.tensor(f[:,:,:k]);a=f[...,0];r=model.m((f-mu)/sd).squeeze(-1)
    z,C=decompose(a,r);q=torch.tensor(qs)
    v=z[:,:,q,torch.arange(k)].mean(-1)
    # prove the raw gather agrees with the actual deployed identity expression
    x,mask=cube(lp,s,d,qs);raw,_=model(torch.tensor(x),torch.tensor(mask),mu,sd)
    err=float((v[1]-raw).abs().max());assert err<1e-5
    mass=float((torch.logsumexp(z[3],dim=1)-torch.logsumexp(a,dim=1)).abs().max())
    assert mass<1e-5
    return v.numpy(),C.squeeze(1).mean(-1).numpy(),err,mass
