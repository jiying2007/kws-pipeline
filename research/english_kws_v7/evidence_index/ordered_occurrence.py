"""Exact diagnostic probability of complete component A then B,
possibly separated by arbitrary decoded tokens. Not an acceptance rule.
"""
import numpy as np
from ctc_occurrence import automaton

def ordered_table(first,second,classes):
    a=automaton(first,classes);b=automaton(second,classes)
    # first accept transitions to second root after consuming the token.
    # second terminal is combined absorbing accept.
    return np.concatenate([a,b+len(a)],axis=0)

def curve_table(logp,dest):
    x=np.asarray(logp,float);d=np.asarray(dest,int)
    if x.ndim!=2 or x.shape[1]<2 or d.ndim!=2 or d.shape[1]!=x.shape[1]-1 or not len(d)or np.any(d<0)or np.any(d>len(d))or not np.isfinite(x).all():raise ValueError("bad table")
    z=x-x.max(1,keepdims=True);p=np.exp(z);p/=p.sum(1,keepdims=True);S,C=len(d),x.shape[1];D=np.zeros((S,C));D[0,0]=1.;A=0.;col=np.broadcast_to(np.arange(1,C)[None,:],d.shape);out=[]
    for row in p:
        total=D.sum(1);n=np.zeros((S+1,C));n[:S,0]=total*row[0];n[:S,1:]=D[:,1:]*row[1:]
        delta=np.maximum(total[:,None]-D[:,1:],0)*row[None,1:]
        np.add.at(n,(d.ravel(),col.ravel()),delta.ravel());A+=n[S].sum();D=n[:S];out.append(A)
        if abs(A+D.sum()-1.)>1e-9:raise ValueError("mass conservation")
    return np.clip(np.asarray(out),0,1)
