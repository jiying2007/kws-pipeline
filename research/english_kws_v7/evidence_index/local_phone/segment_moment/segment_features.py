"""Width-matched orderless and signed-moment summaries of a known physical interval.
Not a streaming boundary detector. Uses only observed hidden frames.
"""
import numpy as np,torch
from torch import nn
MODES=('zero','max','moment')
def prefix(h):
    h=np.asarray(h,dtype=np.float64);n,d=h.shape
    def c(a):return np.concatenate([np.zeros((1,d)),np.cumsum(a,axis=0)],axis=0)
    return c(h),c(h*h),c(h*np.arange(n)[:,None])
def feature(h,p,a,b,mode):
    if not 0<=a<b<=len(h):raise ValueError('interval')
    s,s2,st=p;n=b-a;mean=(s[b]-s[a])/n;std=np.sqrt(np.maximum(0,(s2[b]-s2[a])/n-mean*mean))
    moment=(st[b]-st[a]-(a+(n-1)/2)*(s[b]-s[a]))/n*2/max(1,n-1)
    if mode=='zero':extra=np.zeros_like(mean)
    elif mode=='max':extra=h[a:b].max(0)
    elif mode=='moment':extra=moment
    else:raise ValueError(mode)
    return np.concatenate((mean,std,h[a],h[b-1],extra)).astype(np.float32)
class Head(nn.Module):
    def __init__(self,d=64):
        super().__init__();self.net=nn.Sequential(nn.Linear(d*5,64),nn.LayerNorm(64),nn.ReLU(),nn.Linear(64,39))
    def forward(self,x):return self.net(x)
