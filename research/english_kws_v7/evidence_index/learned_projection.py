"""Fixed TRAIN projection plus zero-init native-dimension residual. No upstream caching guarantees."""
import torch
from torch import nn
class Projection(nn.Module):
    def __init__(self, proj, pm, ps, enabled=True, rank=32):
        super().__init__()
        if proj.ndim!=2 or proj.shape[1]!=256 or proj.shape[0] not in (256,768):raise ValueError('shape')
        if pm.shape!=(256,) or ps.shape!=(256,) or not torch.isfinite(proj).all() or not torch.isfinite(pm).all() or not torch.isfinite(ps).all() or (ps<=0).any():raise ValueError('normalizer')
        self.register_buffer('proj',proj);self.register_buffer('pm',pm);self.register_buffer('ps',ps)
        self.enabled=enabled
        if enabled:
            self.down=nn.Linear(768,rank,bias=False)
            self.up=nn.Linear(rank,256,bias=False)
            nn.init.zeros_(self.up.weight)
    def forward(self,x):
        if x.shape[-1]!=self.proj.shape[0]:raise ValueError('width')
        base=(x@self.proj-self.pm)/self.ps
        if not self.enabled:return base
        z=x if x.shape[-1]==768 else x.repeat_interleave(3,dim=-1)/3**.5
        return base+self.up(self.down(z))
class Projected(nn.Module):
    def __init__(self, projection, head):
        super().__init__();self.projection=projection;self.head=head
    def forward(self,x):return self.head(self.projection(x))
