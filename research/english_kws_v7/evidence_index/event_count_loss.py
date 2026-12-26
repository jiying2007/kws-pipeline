"""Exact, weak-window one-emission event count objective and causal rearm.
Disjoint event windows; all outside frames required blank. No target labels.
"""
import numpy as np

def loss_grad(logits,windows,uniform=False):
    z=np.asarray(logits,float)
    if z.ndim!=1 or not len(z) or not np.isfinite(z).all():raise ValueError('invalid logits')
    p=np.exp(-np.logaddexp(0,-z));blank=np.logaddexp(0,z)
    outside=np.ones(len(z),bool);g=np.zeros(len(z));loss=0.
    if windows:
        for window in windows:
            w=np.asarray(window)
            if w.ndim!=1 or not len(w) or not np.issubdtype(w.dtype,np.integer)or np.any(w<0)or np.any(w>=len(z))or len(np.unique(w))!=len(w)or not np.all(outside[w]):raise ValueError('invalid/non-disjoint window')
            outside[w]=False
            if uniform:s=np.ones(len(w))/len(w);l=blank[w].sum()-z[w].mean()
            else:
                lse=np.logaddexp.reduce(z[w]);s=np.exp(z[w]-lse);l=blank[w].sum()-lse
            loss+=.5*l/len(windows);g[w]=.5*(p[w]-s)/len(windows)
    if outside.any():
        fac=(.5 if windows else 1.)/outside.sum();loss+=fac*blank[outside].sum();g[outside]=fac*p[outside]
    return float(loss),g

def rearm(emission,boundary):
    """Causal edge-triggered state machine, no fixed cooldown. A new boundary
    arms an unused event. Boundary and emission at same tick are ordered.
    """
    e=np.asarray(emission);b=np.asarray(boundary)
    if e.ndim!=1 or e.shape!=b.shape or not np.isfinite(e).all()or not np.isfinite(b).all():raise ValueError('invalid streams')
    armed=False;previous_e=False;previous_b=False;out=[]
    for i,(x,y)in enumerate(zip(e,b)):
        be=y>0;ee=x>0
        if be and not previous_b:armed=True
        if ee and not previous_e and armed:out.append(i);armed=False
        previous_e=ee;previous_b=be
    return np.asarray(out,int)

def competing_loss_grad(logits,events):
    """Exactly one emission of its intended role per disjoint window, either
    role competing with shared blank at every tick. Negative outside windows.
    events: [(role in {0,1}, int indices), ...].
    """
    z=np.asarray(logits,float)
    if z.ndim!=2 or z.shape[1]!=2 or not len(z) or not np.isfinite(z).all():raise ValueError('invalid competing logits')
    normal=np.logaddexp(0,np.logaddexp(z[:,0],z[:,1]));p=np.exp(z-normal[:,None]);g=np.zeros_like(z);outside=np.ones(len(z),bool);loss=0.
    for role,window in events:
        w=np.asarray(window)
        if role not in (0,1) or w.ndim!=1 or not len(w)or not np.issubdtype(w.dtype,np.integer)or np.any(w<0)or np.any(w>=len(z))or len(np.unique(w))!=len(w)or not np.all(outside[w]):raise ValueError('invalid event')
        outside[w]=False;ls=np.logaddexp.reduce(z[w,role]);fac=.5/len(events);loss+=fac*(normal[w].sum()-ls);g[w]=fac*p[w];g[w,role]-=fac*np.exp(z[w,role]-ls)
    if outside.any():
        fac=(.5 if events else 1.)/outside.sum();loss+=fac*normal[outside].sum();g[outside]=fac*p[outside]
    return float(loss),g
