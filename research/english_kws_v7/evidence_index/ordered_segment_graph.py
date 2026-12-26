"""Causal ordered segment lattice with explicit empty/blank path.
Stay/advance token paths inside each interval; graph intervals cannot overlap.
Per-interval raw log mass, legal path count and best path kept separate.
"""
import math
import numpy as np

def ordered_intervals(local,max_ticks):
    x=np.asarray(local,float)
    if x.ndim!=2 or not len(x)or not x.shape[1]or not np.isfinite(x).all()or not 0<max_ticks:raise ValueError('invalid local scores')
    T,S=x.shape;W=min(max_ticks,T);f=np.full((W,T,S),-np.inf);best=f.copy();f[0,:,0]=x[:,0];best[0,:,0]=x[:,0]
    for a in range(1,W):
        q=f[a-1,:-1];p=best[a-1,:-1]
        f[a,1:]=x[1:]+np.logaddexp(q,np.pad(q[:,:-1],((0,0),(1,0)),constant_values=-np.inf))
        best[a,1:]=x[1:]+np.maximum(p,np.pad(p[:,:-1],((0,0),(1,0)),constant_values=-np.inf))
    count=np.full(W,-np.inf)
    for a in range(S-1,W):count[a]=math.lgamma(a+1)-math.lgamma(S)-math.lgamma(a-S+2)
    raw=f[:,:,-1].T;maxpath=best[:,:,-1].T
    normalized=np.full_like(raw,-np.inf);mask=np.isfinite(raw)
    v=np.broadcast_to(count,(T,W));length=np.broadcast_to(np.arange(1,W+1),(T,W));normalized[mask]=(raw[mask]-v[mask])/length[mask]
    return normalized,dict(raw=raw,best=maxpath,log_count=count,forward=f,local=x)

def interval_backward(gradient,cache):
    f=cache['forward'];x=cache['local'];W,T,S=f.shape;g=np.asarray(gradient,float)
    if g.shape!=(T,W)or not np.isfinite(g).all()or np.any(g[~np.isfinite(cache['raw'])]!=0):raise ValueError('invalid interval gradient')
    d=np.zeros_like(f);d[:,:,-1]=g.T/np.arange(1,W+1)[:,None];out=np.zeros_like(x)
    for a in range(W-1,-1,-1):
        u=d[a];out+=u
        if a==0:break
        q=f[a-1,:-1];v=np.pad(q[:,:-1],((0,0),(1,0)),constant_values=-np.inf);den=np.logaddexp(q,v);mask=np.isfinite(den)
        w=np.zeros_like(q);s=w.copy();w[mask]=np.exp(q[mask]-den[mask]);s[mask]=np.exp(v[mask]-den[mask])
        d[a-1,:-1]+=u[1:]*w
        d[a-1,:-1,:-1]+=u[1:,1:]*s[:,1:]
    return out

def _validate(z):
    x=np.asarray(z,float)
    if x.ndim!=3 or min(x.shape)<1 or np.isnan(x).any()or np.isposinf(x).any():raise ValueError('invalid segment lattice')
    t,w,r=x.shape
    invalid=np.arange(w)[None,:]>np.arange(t)[:,None]
    if np.isfinite(x[invalid]).any():raise ValueError('segment starts before time zero')
    return x

def graph_partition(scores,events=None):
    """All disjoint segment paths (events=None), or exactly one segment per
    ordered non-overlapping endpoint bag of required role. Blank is zero.
    Returns log partition and exact edge occupancy.
    """
    z=_validate(scores);T,W,R=z.shape
    K=0 if events is None else len(events)
    # state dimension 1 for unrestricted, otherwise completed occurrence count.
    M=1 if events is None else K+1
    roles=[];allowed=np.zeros((T,K),bool);last=-1
    if events is not None:
        for k,(role,ends)in enumerate(events):
            e=np.asarray(ends)
            if role<0 or role>=R or e.ndim!=1 or not len(e)or not np.issubdtype(e.dtype,np.integer)or np.any(e<0)or np.any(e>=T)or np.any(np.diff(e)<=0)or e[0]<=last:raise ValueError('bad ordered endpoint bags')
            last=e[-1];roles.append(role);allowed[e,k]=True
    F=np.full((T+1,M),-np.inf);F[0,0]=0.
    for t in range(T):
        F[t+1]=F[t];n=min(W,t+1);start=t-np.arange(n)
        if events is None:
            F[t+1,0]=np.logaddexp(F[t+1,0],np.logaddexp.reduce((F[start,0,None]+z[t,:n]).reshape(-1)))
        else:
            for k in np.flatnonzero(allowed[t]):
                v=np.logaddexp.reduce(F[start,k]+z[t,:n,roles[k]])
                F[t+1,k+1]=np.logaddexp(F[t+1,k+1],v)
    target=M-1;loss=float(F[T,target])
    if not np.isfinite(loss):raise ValueError('unreachable required event sequence')
    B=np.full_like(F,-np.inf);B[T,target]=0.;G=np.zeros_like(z)
    # Backward recurrence in boundary-index order. Edges ending at boundary e
    # contribute to B at segment start s and blank preceding boundary.
    for t in range(T-1,-1,-1):
        B[t]=np.logaddexp(B[t],B[t+1]);n=min(W,t+1);start=t-np.arange(n)
        if events is None:
            q=z[t,:n]+B[t+1,0]
            B[start,0]=np.logaddexp(B[start,0],np.logaddexp.reduce(q,axis=1))
            G[t,:n]=np.exp(F[start,0,None]+q-loss)
        else:
            for k in np.flatnonzero(allowed[t]):
                role=roles[k];q=z[t,:n,role]+B[t+1,k+1]
                B[start,k]=np.logaddexp(B[start,k],q)
                G[t,:n,role]+=np.exp(F[start,k]+q-loss)
    if not np.isclose(B[0,0],loss,atol=1e-9,rtol=1e-9):raise RuntimeError('partition mismatch')
    return loss,G

def graph_loss(scores,events):
    a,g=graph_partition(scores);b,h=graph_partition(scores,events)
    return (a-b)/len(scores),(g-h)/len(scores)

def causal_emit(scores):
    """Immediate greedy emission at current tick; never reuse previous prefix."""
    z=_validate(scores);last=-1;out=[]
    for t in range(len(z)):
        n=min(z.shape[1],t-last)
        if n<=0:continue
        j=int(np.argmax(z[t,:n]));a,r=divmod(j,z.shape[2]);v=float(z[t,a,r])
        if v>0:out.append((t-a,t,r,v));last=t
    return out
