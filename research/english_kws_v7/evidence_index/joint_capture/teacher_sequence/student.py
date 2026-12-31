"""Causal compact phone CTC student; no target-word specific model or future-dependent features."""
import numpy as np, torch
from torch import nn
from torch.nn import functional as F
FRAME=400;HOP=160;NFFT=512;NB=40
def mel_bank():
  hz=lambda x:700*(10**(x/2595)-1)
  bins=np.linspace(2595*np.log10(1+70/700),2595*np.log10(1+7600/700),NB+2)
  f=hz(bins);grid=np.arange(NFFT//2+1)*16000/NFFT
  return np.array([np.maximum(0,np.minimum((grid-a)/(b-a),(c-grid)/(c-b)))for a,b,c in zip(f,f[1:],f[2:])],np.float32)
BANK=mel_bank()
def features(pcm):
 x=np.asarray(pcm,dtype=np.float32)/32768.
 if len(x)<FRAME:return np.empty((0,NB),np.float32),np.empty(0,np.int64)
 starts=np.arange(0,len(x)-FRAME+1,HOP);w=x[starts[:,None]+np.arange(FRAME)[None,:]]*np.hanning(FRAME)
 power=abs(np.fft.rfft(w,n=NFFT,axis=1))**2
 return np.log(np.maximum(power@BANK.T,1e-8)).astype(np.float32),starts+FRAME
class Block(nn.Module):
 def __init__(self,n,d):
  super().__init__();self.d=d;self.conv=nn.Conv1d(n,n,3,dilation=d);self.norm=nn.LayerNorm(n)
 def forward(self,x):
  y=self.conv(F.pad(x,(2*self.d,0))).transpose(1,2)
  return x+F.silu(self.norm(y)).transpose(1,2)
class Model(nn.Module):
 def __init__(self,nout,hidden=48):
  super().__init__();self.inp=nn.Linear(NB,hidden);self.blocks=nn.ModuleList([Block(hidden,d)for d in (1,2,4,8)]);self.out=nn.Linear(hidden,nout)
 def forward(self,x):
  x=F.silu(self.inp(x)).transpose(1,2)
  for b in self.blocks:x=b(x)
  return self.out(x.transpose(1,2))
def collapse(x):
 out=[];last=-1
 for i,t in enumerate(x):
  t=int(t)
  if t!=last and t!=0:out.append((t,i))
  last=t
 return out
def sequence_matches(path,query):
 s=[x[0]for x in path]
 return [path[i+len(query)-1][1]for i in range(len(s)-len(query)+1)if s[i:i+len(query)]==query]
