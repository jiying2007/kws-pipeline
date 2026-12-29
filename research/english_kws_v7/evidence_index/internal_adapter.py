"""Low-rank residual inside true ZIPA encoder, not on final logits."""
import torch
from torch import nn
class Residual(nn.Module):
    def __init__(self, a, b, rank=8):
        super().__init__()
        self.down=nn.Linear(a,rank,bias=False)
        self.up=nn.Linear(rank,b,bias=False)
        nn.init.zeros_(self.up.weight)
    def forward(self,x):
        return self.up(self.down(x))
class InternalAdapters(nn.Module):
    def __init__(self, teacher, names, rank=8):
        super().__init__()
        self.names=tuple(names); self.active=True
        modules=dict(teacher.named_modules())
        self.adapters=nn.ModuleList([Residual(modules[n].in_features,modules[n].out_features,rank) for n in names])
        self.handles=[]
        for name, adapter in zip(names,self.adapters):
            def hook(mod,inputs,out,a=adapter):
                return out+a(inputs[0]) if self.active else out
            self.handles.append(modules[name].register_forward_hook(hook))
    def close(self):
        for h in self.handles:h.remove()
        self.handles=[]

def folded_weight(linear, residual):
    """Return new weight tensor; do not mutate checkpoint storage."""
    if not isinstance(linear, nn.Linear):
        raise TypeError("adapter merge requires Linear")
    with torch.no_grad():
        return linear.weight + residual.up.weight @ residual.down.weight
