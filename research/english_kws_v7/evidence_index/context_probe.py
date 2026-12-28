"""Context-twin endpoint probe: preserve current word PCM, vary only preceding context."""
import numpy as np
def context_twins(pcm,start,available,history=3200):
    x=np.asarray(pcm)
    if x.ndim!=1 or x.dtype!=np.int16 or not 0<=start<available<=len(x) or history<0:raise ValueError('invalid PCM interval')
    a=max(0,start-history);pre=history-(start-a)
    y=np.r_[np.zeros(pre,np.int16),x[a:available]];z=y.copy();z[:history]=0
    if len(y)!=history+available-start or not np.array_equal(y[history:],x[start:available]):raise RuntimeError('physical window changed')
    return y,z

def event_eligibility(distance,t,on,end,cut,role):
    d=np.asarray(distance,float);t=np.asarray(t)
    if d.ndim!=3 or d.shape[0]!=len(t) or d.shape[2]!=2 or role not in (0,1):raise ValueError('bad shape')
    starts=t[:,None]-np.arange(d.shape[1])[None,:]*640-880
    mask=(t[:,None]>=end)&(t[:,None]<=end+2560)&(np.abs(starts-on)<=1280)
    valid=mask&np.isfinite(d[:,:,role])
    if not valid.any():return dict(eligible=False,below=False,rank=False,rank_below=False,best=None)
    q=d[:,:,role];k=np.unravel_index(np.argmin(np.where(valid,q,np.inf)),q.shape)
    rank=q<d[:,:,1-role]
    return dict(eligible=True,below=bool(np.any(valid&(q<cut))),rank=bool(np.any(valid&rank)),rank_below=bool(np.any(valid&rank&(q<cut))),best=float(q[k]))
