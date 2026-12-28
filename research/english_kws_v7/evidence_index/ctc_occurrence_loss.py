"""Exact CTC literal-occurrence binary cross entropy and logits gradient.
No closed-set denominator. Both event and no-event masses are explicit.
"""
import numpy as np
from ctc_occurrence import automaton

def occurrence_loss(logp,variants,label):
    x=np.asarray(logp,float)
    if x.ndim!=2 or x.shape[1]<2 or not np.isfinite(x).all()or not 0<=label<=1:raise ValueError("invalid")
    z=x-x.max(1,keepdims=True);p=np.exp(z);p/=p.sum(1,keepdims=True)
    T,C=p.shape;dest=automaton(variants,C);S=len(dest);col=np.broadcast_to(np.arange(1,C)[None,:],dest.shape)
    D=np.zeros((T+1,S,C));A=np.zeros(T+1);D[0,0,0]=1.
    for t,row in enumerate(p):
        old=D[t];total=old.sum(1);n=np.zeros((S+1,C));n[:S,0]=total*row[0];n[:S,1:]=old[:,1:]*row[1:]
        delta=np.maximum(total[:,None]-old[:,1:],0)*row[None,1:]
        np.add.at(n,(dest.ravel(),col.ravel()),delta.ravel());D[t+1]=n[:S];A[t+1]=A[t]+n[S].sum()
    yes=A[-1];no=D[-1].sum()
    if abs(yes+no-1)>1e-9:raise ValueError("mass conservation")
    if (label>0 and yes<=0)or(label<1 and no<=0):return None
    g=p.copy();loss=0.
    for target,w,mass in ((True,label,yes),(False,1-label,no)):
        if w==0:continue
        loss-=w*np.log(mass)
        b=np.full((S+1,C),float(not target));b[S]=float(target);ba=float(target)
        for t in range(T-1,-1,-1):
            row=p[t];old=D[t];tot=old.sum(1);bnext=b;append=bnext[dest,col]
            count=np.empty(C);count[0]=row[0]*(tot@bnext[:S,0]+A[t]*ba)
            count[1:]=row[1:]*(np.sum(old[:,1:]*bnext[:S,1:]+np.maximum(tot[:,None]-old[:,1:],0)*append,axis=0)+A[t]*ba)
            if abs(count.sum()-mass)>max(1e-10,mass*1e-7):raise ValueError("backward mass")
            g[t]-=w*count/mass
            fixed=row[0]*bnext[:S,0]+(append*row[None,1:]).sum(1)
            b=np.empty((S+1,C));b[:S,0]=fixed;b[:S,1:]=fixed[:,None]+row[None,1:]*(bnext[:S,1:]-append);b[S]=ba
    return float(loss),g,float(yes)
