"""Utterance-level occupancy lower-bound auxiliary, no frame timing labels.
Reference occurrence count imposes a CTC nonblank occupancy lower bound.
"""
import numpy as np
def coverage_loss(logp,query):
    x=np.asarray(logp,float);q=np.asarray(query,int)
    if x.ndim!=2 or not len(x)or not len(q)or not np.isfinite(x).all()or np.any(q<=0)or np.any(q>=x.shape[1])or len(q)>len(x):raise ValueError("invalid")
    u=x-x.max(1,keepdims=True);p=np.exp(u);p/=p.sum(1,keepdims=True);a=p.mean(0);rho=len(q)/len(p);y=np.bincount(q,minlength=x.shape[1]).astype(float)/len(p);y[0]=1-rho
    loss=-float(np.sum(y*np.log(np.maximum(a,1e-300))));g=-y/np.maximum(a,1e-300)/len(p);return loss,p*(g[None,:]-(p*g[None,:]).sum(1,keepdims=True)),float(1-a[0])
