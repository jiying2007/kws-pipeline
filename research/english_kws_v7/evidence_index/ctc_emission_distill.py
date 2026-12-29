"""Reusable GRU emission head and factorized blank/nonblank posterior KD."""
import torch
from torch import nn
class EmissionHead(nn.Module):
    def __init__(self,dim=672,h=96):
        super().__init__();self.proj=nn.Linear(dim,h);self.gru=nn.GRU(h,h,batch_first=True);self.out=nn.Linear(h,127)
    def forward(self,x):
        z,_=self.gru(torch.relu(self.proj(x)));return self.out(z).log_softmax(-1)
def frame_kl(lp,T,mask,factorized=False):
    if lp.shape!=T.shape or mask.shape!=lp.shape[:2] or not mask.any():raise ValueError('invalid KD mask')
    a=lp[mask];b=T[mask];p=b.exp()
    if not factorized:return (p*(b-a)).sum(1).mean()
    ln=torch.logsumexp(a[:,1:],1);tn=torch.logsumexp(b[:,1:],1);bp=torch.stack([b[:,0],tn],1);ap=torch.stack([a[:,0],ln],1)
    binary=(bp.exp()*(bp-ap)).sum(1).mean()
    cond_t=b[:,1:]-tn[:,None];cond_s=a[:,1:]-ln[:,None];w=tn.exp()
    cond=(cond_t.exp()*(cond_t-cond_s)).sum(1)
    return binary+(w*cond).sum()/w.sum().clamp_min(1e-6)
