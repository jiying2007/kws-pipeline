"""Exact probability that at least one literal token query occurs anywhere
in a CTC-collapsed sequence. Independent of closed-role normalization.
This is model posterior mass, not calibrated product probability or FAR.
"""
import numpy as np

def automaton(variants,classes):
    vs=sorted(set(map(tuple,variants)))
    if not vs or any(not q or any(not isinstance(k,(int,np.integer))or not 0<k<classes for k in q)for q in vs):raise ValueError("bad variants")
    prefixes=sorted({()}|{q[:i]for q in vs for i in range(1,len(q))},key=lambda x:(len(x),x))
    ind={p:i for i,p in enumerate(prefixes)};S=len(prefixes);dest=np.zeros((S,classes-1),np.int64)
    for i,p in enumerate(prefixes):
        for k in range(1,classes):
            t=p+(k,)
            if any(len(q)<=len(t)and t[-len(q):]==q for q in vs):dest[i,k-1]=S
            else:
                dest[i,k-1]=max((j for q,j in ind.items()if not q or (len(q)<=len(t) and t[-len(q):]==q)),key=lambda j:len(prefixes[j]))
    return dest

def occurrence_probability(logp,variants):
    x=np.asarray(logp,float)
    if x.ndim!=2 or x.shape[1]<2 or not np.isfinite(x).all():raise ValueError("bad emissions")
    z=x-x.max(1,keepdims=True);p=np.exp(z);p/=p.sum(1,keepdims=True)
    C=x.shape[1];dest=automaton(variants,C);S=len(dest)
    D=np.zeros((S,C));D[0,0]=1.;accepted=0.;col=np.broadcast_to(np.arange(1,C)[None,:],dest.shape)
    for row in p:
        total=D.sum(1);n=np.zeros((S+1,C));n[:S,0]=total*row[0];n[:S,1:]=D[:,1:]*row[1:]
        delta=np.maximum(total[:,None]-D[:,1:],0)*row[None,1:]
        np.add.at(n,(dest.ravel(),col.ravel()),delta.ravel())
        accepted+=n[S].sum();D=n[:S]
    if abs(accepted+D.sum()-1)>1e-9:raise ValueError("probability conservation")
    return float(np.clip(accepted,0,1))

def occurrence_curve(logp,variants):
    """Causal emissions only: exact accumulated occurrence after each frame."""
    x=np.asarray(logp,float)
    if x.ndim!=2 or x.shape[1]<2 or not np.isfinite(x).all():raise ValueError("bad emission")
    z=x-x.max(1,keepdims=True);p=np.exp(z);p/=p.sum(1,keepdims=True)
    C=x.shape[1];dest=automaton(variants,C);S=len(dest);D=np.zeros((S,C));D[0,0]=1.;A=0.;col=np.broadcast_to(np.arange(1,C)[None,:],dest.shape);out=[]
    for row in p:
        total=D.sum(1);n=np.zeros((S+1,C));n[:S,0]=total*row[0];n[:S,1:]=D[:,1:]*row[1:]
        delta=np.maximum(total[:,None]-D[:,1:],0)*row[None,1:]
        np.add.at(n,(dest.ravel(),col.ravel()),delta.ravel());A+=n[S].sum();D=n[:S];out.append(A)
        if abs(A+D.sum()-1)>1e-9:raise ValueError("mass conservation")
    return np.clip(np.asarray(out),0,1)
