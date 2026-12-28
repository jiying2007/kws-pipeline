"""Direct complete-span identity/blank supervision with fixed span anchors."""
import numpy as np

def span_ce(z,anchors):
    z=np.asarray(z,float)
    if z.ndim!=3 or z.shape[-1]!=2 or np.isnan(z).any() or np.isposinf(z).any() or not anchors:raise ValueError('invalid lattice or anchors')
    g=np.zeros_like(z);loss=0.;seen=set()
    for t,a,r in anchors:
        if not (0<=t<z.shape[0]and 0<=a<z.shape[1]and r in (-1,0,1))or(t,a)in seen:raise ValueError('invalid anchor')
        seen.add((t,a));v=z[t,a];mass=float(np.logaddexp.reduce(np.r_[0.,v]))
        if r>=0 and not np.isfinite(v[r]):raise ValueError('impossible positive span')
        loss+=mass-(0. if r<0 else v[r]);g[t,a]=np.exp(v-mass)
        if r>=0:g[t,a,r]-=1
    return loss/len(anchors),g/len(anchors)
