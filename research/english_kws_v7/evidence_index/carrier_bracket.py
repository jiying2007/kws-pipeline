"""Offline, observer-independent carrier bracket; never a streaming detector."""
import numpy as np
def normalized_frames(mel):
    a=np.asarray(mel,float)
    if a.ndim!=2 or not len(a) or not np.isfinite(a).all():raise ValueError('invalid features')
    a=a-a.mean(1,keepdims=True)
    return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-8)
def anchored_path_cost(template,signal):
    """Anchored beginning, flexible end; monotone unit/skip transitions, mean path cost."""
    a=np.asarray(template,float);b=np.asarray(signal,float)
    if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[1] or min(len(a),len(b))<2:raise ValueError('invalid sequences')
    cost=np.maximum(0,1-a@b.T);n,m=cost.shape
    S=np.full((n,m),np.inf);L=np.zeros((n,m),int);S[0,0]=cost[0,0];L[0,0]=1
    for i in range(1,n):
        for j in range(1,m):
            choices=[(i-1,j-1)]
            if j>=2:choices.append((i-1,j-2))
            if i>=2:choices.append((i-2,j-1))
            u,v=min(choices,key=lambda z:S[z])
            if np.isfinite(S[u,v]):
                S[i,j]=S[u,v]+cost[i,j];L[i,j]=L[u,v]+1
    return np.divide(S[-1],L[-1],out=np.full(m,np.inf),where=L[-1]>0)
def bracket(mel,centers,energy,prefix,suffix,lower=1280,upper=19200,max_cost=.45):
    f=normalized_frames(mel);t=np.asarray(centers)
    if t.shape!=(len(f),)or not np.all(np.diff(t)>0):raise ValueError('invalid clock')
    k=np.flatnonzero((t>=energy[0])&(t<=energy[1]))
    if len(k)<5:return dict(eligible=False,reason='short energy region')
    x=f[k];pre=normalized_frames(prefix);post=normalized_frames(suffix)
    c0=anchored_path_cost(pre,x);c1=anchored_path_cost(post[::-1],x[::-1])
    # end points correspond to nominal frame centers. No threshold selected from observer outcomes.
    hi0=min(len(x),int(1.6*len(pre))+1);lo0=max(1,int(.5*len(pre))-1)
    hi1=min(len(x),int(1.6*len(post))+1);lo1=max(1,int(.5*len(post))-1)
    best=None
    for u in range(lo0,hi0):
        for v in range(lo1,hi1):
            # prefix and suffix anchors cannot overlap; word-region interval between their centers.
            a=int(t[k[u]]+80);b=int(t[k[len(x)-1-v]]-80)
            if not lower<=b-a<=upper or not np.isfinite(c0[u]+c1[v]):continue
            key=(float(c0[u]+c1[v]),u,v)
            if best is None or key<best[0]:best=(key,a,b,float(c0[u]),float(c1[v]))
    if best is None:return dict(eligible=False,reason='no bounded nonoverlapping paths')
    _,a,b,u,v=best
    return dict(eligible=u<=max_cost and v<=max_cost,reason='matched'if u<=max_cost and v<=max_cost else'cost above fixed ceiling',span=[a,b],prefix_cost=u,suffix_cost=v)

def causal_prefix_onset(samples,threshold=320):
    """Fixed-threshold causality control; not a qualified VAD."""
    p=np.asarray(samples);n=len(p)//160
    if p.ndim!=1 or not np.isfinite(p).all() or threshold<=0:raise ValueError('bad prefix')
    if n<2:return None
    r=np.sqrt(np.mean(p[:n*160].astype(float).reshape(n,160)**2,axis=1))
    i=np.flatnonzero((r[:-1]>=threshold)&(r[1:]>=threshold))
    if not len(i):return None
    k=int(i[0]);return [k*160,(k+2)*160]
