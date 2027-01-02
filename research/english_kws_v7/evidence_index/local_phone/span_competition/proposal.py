"""Causal, query-agnostic duration choice for the *known slot count*.
At a fixed end cadence, choose one of the available durations; no future.
Not a general word proposal system. Scorer unchanged, no threshold fitted.
"""
import numpy as np
def features(lp,s,d,k):
    # Different duration candidates can use only prefix through end e.
    # Probability-derived summaries: mean and standard deviation, four
    # quarter-bin means, and preceding/start/end local contrasts.
    e=s+d;v=np.exp(lp.astype(np.float64));speech=1-v[:,-1];top=v[:,:39].max(1)
    # entropy and adjacent total variation depend only on past.
    entropy=-(v*lp).sum(1);change=np.r_[0,np.abs(v[1:]-v[:-1]).sum(1)/2]
    x=np.stack((speech,top,entropy,change),1);p=np.r_[np.zeros((1,4)),np.cumsum(x,0)];p2=np.r_[np.zeros((1,4)),np.cumsum(x*x,0)]
    a=(p[e]-p[s])/d[:,None];sd=np.sqrt(np.maximum(0,(p2[e]-p2[s])/d[:,None]-a*a))
    qs=s[:,None]+d[:,None]*np.arange(5)[None,:]//4
    z=np.diff(p[qs],axis=1)/np.maximum(1,np.diff(qs,axis=1))[:,:,None]
    prev=np.maximum(0,s-3);pr=(p[s]-p[prev])/np.maximum(1,s-prev)[:,None]
    # only relative geometry, no absolute sample index or utterance length
    return np.c_[a,sd,z.reshape(len(s),-1),pr,z[:,0]-pr,z[:,-1]-z[:,0],d/k].astype(np.float32)
def heuristic(f):
    # Speech occupancy and local phone confidence, penalize speech before start.
    return f[:,0]+f[:,1]-.5*f[:,24]
def choose(s,d,rank,phase,cadence=5):
    e=s+d;selected=[]
    for end in sorted(set(e[(e%cadence)==phase])):
        ix=np.flatnonzero(e==end);ix=ix[np.argsort(d[ix],kind='stable')]
        if rank is None:sel=ix[(end//cadence)%len(ix)]
        else:sel=ix[np.argmax(rank[ix])]
        selected.append(sel)
    return np.asarray(selected,int)
def near_mask(s,d,lo,hi):
    e=s+d;L=hi-lo;ov=np.maximum(0,np.minimum(e,hi)-np.maximum(s,lo));return (ov/(d+L-ov)>=.5)&(np.abs(e-hi)<=8)
