"""Geometry-only diagnostic for a one-phone minimal pair; not runtime labels."""
import numpy as np
def means(x,a,b):
    return float(x[a:b].mean()) if b>a else None
def readouts(lp,s,L,q,f,support):
    q=np.asarray(q,int);f=np.asarray(f,int);d=np.flatnonzero(q!=f)
    if len(d)!=1:raise ValueError("not a single-slot foil")
    j=int(d[0]);k=len(q);a=s+j*L//k;b=s+(j+1)*L//k;u,v=support;T=b-a;e=s+L
    if not (0<=s<e<=len(lp) and 0<=u<v<=len(lp) and T>0):raise ValueError("geometry")
    m=lp[:,q[j]]-lp[:,f[j]];out=dict(bin=means(m,a,b),overlap=means(m,max(a,u),min(b,v)),support_inside=means(m,max(s,u),min(e,v)),native=means(m,u,v),native_wholly_inside=bool(s<=u<v<=e),overlap_frames=max(0,min(b,v)-max(a,u)),bin_length=T,native_length=v-u,critical=j,k=k)
    # Whole released-span matched-length, actual bin and native-centered interval.
    center=(u+v-T)//2;nc=max(s,min(e-T,center))
    out['center']=means(m,nc,nc+T);out['center_unclipped']=bool(center==nc)
    off=nc-a;mir=a-off
    out['mirror']=means(m,mir,mir+T) if s<=mir and mir+T<=e and off!=0 else None
    # Equally long offset controls around native center, no clipping.
    step=max(1,T//2)
    for sign,name in [(-1,'left'),(1,'right')]:
        z=nc+sign*step;out[name]=means(m,z,z+T) if s<=z and z+T<=e else None
    out['shift']=off;return out
