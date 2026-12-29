"""Selected causal window evidence and bag-event loss, no teacher at inference.
Every query phone has its own conditional state; all labels must be represented.
"""
import numpy as np
from conditional_state_locator import endpoint_states

def aligned_state_evidence(logp,energies,feature,phones,classifier):
    p=np.asarray(logp,dtype=float);e=np.asarray(energies,dtype=float);x=np.asarray(feature,dtype=float);y=np.asarray(phones,dtype=int)
    if p.ndim!=2 or x.ndim!=2 or len(p)!=len(x) or p.shape[1]<2 or np.any(y<=0)or np.any(y>=p.shape[1]):raise ValueError('bad aligned inputs')
    _,o=endpoint_states(e,y);a=o[:,::2];a=a/a.sum(0,keepdims=True)
    q=a.T@p;sel=q[np.arange(len(y)),y];r=q.copy();r[:,0]=-np.inf;r[np.arange(len(y)),y]=-np.inf
    contrast=sel-r.max(1)
    # Explicit state-relative phone classifier; class 0 excluded and missing
    # classes mapped to neutral evidence (not fabricated confident labels).
    z=(a.T@x-classifier['mu'])/classifier['sd']@classifier['w']+classifier['b'];valid=np.asarray(classifier['present'],bool)
    coeff=valid[y];z[:,~valid]=-np.inf;zz=np.where(coeff,z[np.arange(len(y)),y],0.)
    r=z.copy();r[np.arange(len(y)),y]=-np.inf
    local=np.where(coeff,zz-r.max(1),0.)
    if not np.isfinite(local).all():raise ValueError('insufficient phone classes')
    center=a.T@np.arange(len(a));spread=np.sqrt(np.maximum(0.,a.T@(np.arange(len(a))**2)-center**2))
    return np.stack([sel,contrast,zz,local,np.log1p(spread),coeff.astype(float)],axis=1)

def aggregate_state_evidence(state):
    a=np.asarray(state,dtype=float)
    if a.ndim!=2 or not len(a)or not np.isfinite(a).all():raise ValueError('bad state evidence')
    # Retain weakest/last state and lower-tail evidence; mean alone loses suffix.
    return np.concatenate([a.mean(0),a.min(0),a[-1],np.sort(a,axis=0)[min(len(a)-1,len(a)//4)],a.std(0)])

def smooth_max_bag(logits,temperature=.5):
    """Log-mean-exp smooth maximum, invariant to duplicating every window."""
    z=np.asarray(logits,dtype=float)
    if z.ndim!=1 or not len(z) or not np.isfinite(z).all()or not np.isfinite(temperature)or temperature<=0:raise ValueError('invalid bag')
    v=z/temperature;m=v.max();w=np.exp(v-m);den=w.sum()
    return float(temperature*(m+np.log(den/len(z)))),w/den

def bag_event_loss(logits,label,temperature=.5):
    if label not in (0,1):raise ValueError('bad label')
    s,g=smooth_max_bag(logits,temperature)
    return float(np.logaddexp(0,s)-label*s),(np.exp(-np.logaddexp(0,-s))-label)*g

def hard_bag_event_loss(logits,label):
    """Exact max event criterion (first tie), no threshold shift."""
    z=np.asarray(logits,dtype=float)
    if z.ndim!=1 or not len(z)or not np.isfinite(z).all()or label not in (0,1):raise ValueError('bad event bag')
    i=int(np.argmax(z));s=float(z[i]);g=np.zeros_like(z);g[i]=np.exp(-np.logaddexp(0,-s))-label
    return float(np.logaddexp(0,s)-label*s),g
