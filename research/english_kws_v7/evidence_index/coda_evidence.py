"""Causal multi-resolution local coda evidence, smooth bag objective.
A bag contains observed frames only; learned score is not calibrated wake probability.
"""
import numpy as np

def causal_features(x,clock=10):
    a=np.asarray(x,dtype=float)
    if a.ndim!=2 or not len(a) or a.shape[1]!=80 or not np.isfinite(a).all() or clock not in (10,40):raise ValueError('invalid feature clock')
    if clock==40:
        a=a[:len(a)//4*4]
        if not len(a):raise ValueError('insufficient frames')
        a=a.reshape(-1,4,80).mean(1)
    def past(n):
        # repeat the first observed row before start, no future.
        z=np.concatenate([np.repeat(a[:1],n-1,axis=0),a]);c=np.vstack([np.zeros((1,80)),np.cumsum(z,axis=0)])
        return (c[n:]-c[:-n])/n
    s=past(3 if clock==10 else 1);l=past(7 if clock==10 else 2)
    return np.concatenate((a,s,l,a-s),axis=1)

def bag_score_gradient(x,w,b,tau=2.):
    x=np.asarray(x,dtype=float);w=np.asarray(w,dtype=float)
    if x.ndim!=2 or not len(x)or w.shape!=(x.shape[1],)or not np.isfinite(x).all()or not np.isfinite(w).all()or not np.isfinite(b)or tau<=0 or not np.isfinite(tau):raise ValueError('invalid bag')
    u=x@w+b;z=tau*u;mx=z.max();v=np.exp(z-mx);v/=v.sum()
    score=(mx+np.log(np.exp(z-mx).sum())-np.log(len(z)))/tau
    return float(score),v@x,1.

def bag_loss_gradient(x,w,b,y,tau=2.):
    if y not in (-1,1):raise ValueError('invalid class')
    s,g,h=bag_score_gradient(x,w,b,tau);d=-y*np.exp(-np.logaddexp(0,y*s))
    return float(np.logaddexp(0,-y*s)),d*g,float(d*h)

def delayed_local_gate(event_sample,frame_samples,logits,lookback,delay,present,tau=2.):
    """Causal emission after fixed delay, using only frames completed by emission.
    A complete queried word with a coda requires positive local evidence; base
    requires negative. Missing/incomplete lookahead abstains rather than firing.
    """
    t=np.asarray(frame_samples);v=np.asarray(logits,dtype=float)
    if t.ndim!=1 or v.shape!=t.shape or len(t)<1 or not np.isfinite(v).all()or np.any(np.diff(t)<=0)or lookback<0 or delay<0 or tau<=0:raise ValueError('invalid clock')
    end=event_sample+delay
    if end>t[-1]:return None
    a=v[(t>=event_sample-lookback)&(t<=end)]
    if not len(a):return None
    z=tau*a;score=float((np.logaddexp.reduce(z)-np.log(len(z)))/tau)
    return dict(emission=int(end),score=score,accept=bool(score>0 if present else score<0))
