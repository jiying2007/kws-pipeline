"""Stable-track exact CTC composition. Never switch track inside a keyword path.
A learned single track can still switch physical speakers; actual split-query negatives remain necessary.
"""
import numpy as np
def exact_ctc(prob,query):
    a=np.asarray(prob,dtype=np.float64);q=np.asarray(query,dtype=int)
    if a.ndim!=2 or len(a)==0 or len(q)==0 or np.any(q<=0)or np.any(q>=a.shape[1])or not np.isfinite(a).all()or np.any(a<0)or not np.allclose(a.sum(1),1,atol=1e-7):raise ValueError('invalid CTC input')
    z=np.zeros(2*len(q)+1,dtype=int);z[1::2]=q;f=np.zeros(len(z));f[0]=a[0,0];f[1]=a[0,q[0]]
    for r in a[1:]:
        v=f.copy();v[1:]+=f[:-1]
        for i in range(2,len(z)):
            if z[i]!=0 and z[i]!=z[i-2]:v[i]+=f[i-2]
        f=r[z]*v
    return float(f[-1]+f[-2])
def stable_track_scores(tracks,query):
    scores=np.array([exact_ctc(p,query)for p in tracks],dtype=np.float64)
    if not len(scores):raise ValueError('no tracks')
    return scores,float(scores.max())
