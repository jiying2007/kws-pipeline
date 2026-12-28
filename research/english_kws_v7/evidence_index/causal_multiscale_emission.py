"""Compact multiscale causal acoustic encoder, with no temporal normalization or future frames."""
import torch
from torch import nn
import torch.nn.functional as F
class CausalBlock(nn.Module):
    def __init__(self,h,dilation):
        super().__init__();self.dilation=dilation
        self.dw=nn.Conv1d(h,h,3,dilation=dilation,groups=h)
        self.pw=nn.Linear(h,h);self.norm=nn.LayerNorm(h)
    def forward(self,x):
        v=self.dw(F.pad(x.transpose(1,2),(2*self.dilation,0))).transpose(1,2)
        return self.norm(x+self.pw(F.silu(v)))
class CausalMultiscaleEmission(nn.Module):
    def __init__(self,dim=160,h=64,classes=127):
        super().__init__();self.proj=nn.Linear(dim,h);self.blocks=nn.ModuleList([CausalBlock(h,d)for d in (1,2,4)])
        self.gru=nn.GRU(h,h,num_layers=2,batch_first=True);self.out=nn.Linear(h,classes)
    def forward(self,x):
        x=F.silu(self.proj(x))
        for b in self.blocks:x=b(x)
        x,_=self.gru(x);return self.out(x).log_softmax(-1)

def initial_stream_state(model,batch,device=None,dtype=None):
    """Zero state for one new stream; per-layer left-context cache and GRU state."""
    p=next(model.parameters());device=p.device if device is None else device;dtype=p.dtype if dtype is None else dtype
    h=model.proj.out_features
    return tuple(torch.zeros(batch,2*b.dilation,h,device=device,dtype=dtype)for b in model.blocks),torch.zeros(model.gru.num_layers,batch,h,device=device,dtype=dtype)

def stream_step(model, x, state):
    """Same-start chunked equivalence; not equivalent to resetting overlapping windows."""
    caches,h=state
    if x.ndim!=3 or x.shape[1]==0 or len(caches)!=len(model.blocks):
        raise ValueError("invalid stream chunk or state")
    x=F.silu(model.proj(x));next_cache=[]
    for block,cache in zip(model.blocks,caches):
        if cache.shape!=(x.shape[0],2*block.dilation,x.shape[2]):
            raise ValueError("invalid convolution state")
        joined=torch.cat([cache,x],1)
        v=block.dw(joined.transpose(1,2)).transpose(1,2)
        next_cache.append(joined[:,-2*block.dilation:].contiguous())
        x=block.norm(x+block.pw(F.silu(v)))
    x,h=model.gru(x,h)
    return model.out(x).log_softmax(-1),(tuple(next_cache),h)
