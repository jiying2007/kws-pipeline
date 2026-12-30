"""Causal mixture-only tiny delay-estimation model; analytic regularized two-source inverse.
No known geometry at inference other than bounded microphone spacing and maximum clock offset."""
import numpy as np,torch
from torch import nn
MAX_DELAY=2.25
class DirectionNet(nn.Module):
 def __init__(self,bands=32,hidden=32):
  super().__init__();self.rnn=nn.GRU(4*bands,hidden,batch_first=True);self.out=nn.Linear(hidden,3)
 def forward(self,x,hidden=None):
  y,h=self.rnn(x,hidden);z=self.out(y);return torch.cat((MAX_DELAY*torch.tanh(z[...,:2]),z[...,2:]),-1),h
def spatial_inverse(Z,dt,di,confidence,n=320,regularization=.05):
 """Current frame only, analytic regularized least squares from predicted delays."""
 dt=np.asarray(dt,dtype=np.float64);di=np.asarray(di,dtype=np.float64);confidence=np.asarray(confidence,dtype=np.float64)
 if Z.ndim!=3 or Z.shape[1]!=2 or any(v.shape!=(len(Z),)for v in (dt,di,confidence)) or not np.isfinite(dt).all()or not np.isfinite(di).all()or not np.isfinite(confidence).all():raise ValueError('invalid')
 w=2*np.pi*np.arange(Z.shape[2])/n
 p=np.exp(-1j*dt[:,None]*w[None,:]);q=np.exp(-1j*di[:,None]*w[None,:])
 # Normal equation A^H A + λ I, diagonal 2+λ; offdiagonal 1+conj(p)*q.
 d=2+regularization;b=1+p.conj()*q;det=d*d-np.abs(b)**2
 e=Z[:,0]+p.conj()*Z[:,1];f=Z[:,0]+q.conj()*Z[:,1];estimate=(d*e-b*f)/det
 # Fixed no-fit soft confidence and separation, avoid inversion for ambiguous or clean input.
 gate=np.clip((confidence-.5)*2,0,1)*np.clip((np.abs(dt-di)-.7)/.8,0,1)
 out=Z[:,0]*(1-gate[:,None])+estimate*gate[:,None]
 return out.astype(np.complex64),gate.astype(np.float32)
