"""Repair only the final-stack direct 512 channels using noisy fused features."""
import torch
from torch import nn
class RouteAdapter(nn.Module):
    def __init__(self,mean,std,cross_band:bool):
        super().__init__()
        if mean.shape!=(1024,) or std.shape!=(1024,) or (std<=0).any():raise ValueError("invalid normalization")
        self.register_buffer('mean',mean.clone());self.register_buffer('std',std.clone());self.cross_band=bool(cross_band)
        self.fc1=nn.Linear(1024,128);self.fc2=nn.Linear(128,512);nn.init.zeros_(self.fc2.weight);nn.init.zeros_(self.fc2.bias)
    def forward(self,x):
        if x.ndim!=3 or x.shape[-1]!=1024:raise ValueError("invalid fused shape")
        z=(x-self.mean)/self.std
        if not self.cross_band:z=torch.cat((z[...,:512],torch.zeros_like(z[...,512:])),dim=-1)
        delta=2.*torch.tanh(self.fc2(torch.nn.functional.silu(self.fc1(z))))*self.std[:512]
        return torch.cat((x[...,:512]+delta,x[...,512:]),dim=-1)
