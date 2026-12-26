"""Weak acoustic template localisation in a continuous representation.

Reference and carrier are separately rendered recordings of the same content.
No claim of independent phonetic boundary truth. Equal-weight view scores,
length-resampled cosine matching, and deterministic tie rules. No model fitting.
"""
import numpy as np

def _unit(x):
    a=np.asarray(x,dtype=np.float64)
    if a.ndim!=2 or not a.size or not np.isfinite(a).all():raise ValueError('bad anchor view')
    return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)

def _resample(a,n):
    if len(a)==1:return np.repeat(a,n,axis=0)
    t=np.linspace(0,len(a)-1,n);lo=t.astype(int);hi=np.minimum(lo+1,len(a)-1);f=t-lo
    return _unit(a[lo]*(1-f[:,None])+a[hi]*f[:,None])

def template_anchor(reference,carrier,min_ratio=.65,max_ratio=1.5):
    """Return fused and per-view best [start,end) on carrier tick clock.
    The two bounds are fixed length priors, not learned acoustic truth.
    """
    if len(reference)!=len(carrier)or not len(reference) or not 0<min_ratio<=max_ratio:raise ValueError('bad anchor inputs')
    rr=[_unit(x)for x in reference];cc=[_unit(x)for x in carrier]
    R,T=len(rr[0]),len(cc[0])
    if any(len(a)!=R or len(b)!=T or a.shape[1]!=b.shape[1]for a,b in zip(rr,cc)):raise ValueError('view clocks differ')
    low=max(1,int(np.ceil(R*min_ratio)));high=min(T,int(np.floor(R*max_ratio)))
    if low>high:raise ValueError('no legal length')
    best=[None]*(len(rr)+1)
    def consider(k,values,L):
        i=int(np.argmax(values));v=float(values[i]);candidate=(v,i,i+L)
        if best[k]is None or (v,-i,-L)>(best[k][0],-best[k][1],-(best[k][2]-best[k][1])):best[k]=candidate
    for L in range(low,high+1):
        views=[]
        for k,(a,b)in enumerate(zip(rr,cc)):
            q=_resample(a,L);windows=np.lib.stride_tricks.sliding_window_view(b,L,axis=0)
            scores=np.einsum('ndl,ld->n',windows,q,optimize=True)/L
            consider(k+1,scores,L);views.append(scores)
        consider(0,np.mean(views,axis=0),L)
    return dict(fused=best[0],views=best[1:],reference_ticks=R)

def anchor_window_mask(ticks,age_max,start,end,tolerance):
    """Permit starts and exclusive ends near the weak anchor, not truth."""
    if any(type(v)!=int for v in (ticks,age_max,start,end,tolerance))or not 0<=start<end<=ticks or min(ticks,age_max)<1 or tolerance<0:raise ValueError('invalid window')
    t=np.arange(ticks)[:,None];a=np.arange(age_max)[None,:]
    return (abs(t-a-start)<=tolerance)&(abs(t+1-end)<=tolerance)&(t-a>=0)
