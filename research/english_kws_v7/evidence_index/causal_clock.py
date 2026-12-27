"""Same spectral/physical 4x40 context sampled at 40 or 20 ms, causal only."""
import numpy as np
def stack_clock(mel,rate):
    a=np.asarray(mel)
    if a.ndim!=2 or a.shape[1]!=80 or not len(a)or not np.isfinite(a).all()or rate not in (20,40):raise ValueError('invalid clock')
    f=a.reshape(-1,40,2).mean(2);hop=rate//10
    if rate==40:
        n=len(f)//4;return f[:n*4].reshape(n,160),np.arange(n)*640+880
    n=len(f)//2
    if not n:return np.empty((0,160),dtype=f.dtype),np.empty(0,int)
    p=np.pad(f[:n*2],((2,0),(0,0)))
    out=np.stack([p[2*k:2*k+4].reshape(160)for k in range(n)])
    return out,np.arange(n)*320+560
def anchor_index(time,available):
    k=int(np.searchsorted(time,available,side='left'))
    return k if k<len(time)else None
def aux_loss(hidden,W,b,targets,smoothing=.05):
    h=np.asarray(hidden,float);w=np.asarray(W,float);y=np.asarray(targets,int)
    if h.ndim!=2 or w.ndim!=2 or h.shape[1]!=w.shape[0]or b.shape!=(w.shape[1],)or len(y)!=len(h)or np.any(y<0)or np.any(y>=w.shape[1])or not 0<=smoothing<1:raise ValueError('invalid auxiliary')
    z=h@w+b;z-=z.max(1,keepdims=True);lp=z-np.log(np.exp(z).sum(1,keepdims=True));q=np.full_like(lp,smoothing/w.shape[1]);q[np.arange(len(y)),y]+=1-smoothing;d=(np.exp(lp)-q)/len(y)
    return float(-np.sum(q*lp)/len(y)),d@w.T,h.T@d,d.sum(0)
