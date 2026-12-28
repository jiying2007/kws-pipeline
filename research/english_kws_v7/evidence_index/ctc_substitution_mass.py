"""Exact full-CTC path mass for zero/single substitution and arbitrary same-length strings.
Every collapsed string is counted once by frame paths. No text-dependent competitor labels.
Diagnostic on a registered clip, not autonomous streaming occurrence.
"""
import numpy as np
def substitution_mass(logp,query):
    x=np.asarray(logp,float);q=np.asarray(query)
    if x.ndim!=2 or x.shape[1]<2 or not np.isfinite(x).all() or q.ndim!=1 or not len(q) or q.dtype.kind not in 'iu' or np.any(q<=0) or np.any(q>=x.shape[1]):raise ValueError('invalid CTC input')
    p=np.exp(x-x.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
    L=len(q);C=x.shape[1];d=np.zeros((L+1,2,C));d[0,0,0]=1.
    a=np.zeros((L+1,C));a[0,0]=1.;match=np.arange(1,C)[None,:]==q[:,None]
    for row in p:
        # blank, repeated nonblank and genuine new label.
        total=d.sum(2);nd=np.zeros_like(d);nd[:,:,0]=total*row[0];nd[:,:,1:]=d[:,:,1:]*row[1:]
        diff=np.maximum(total[:-1,:,None]-d[:-1,:,1:],0.)*row[None,None,1:]
        nd[1:,0,1:]+=diff[:,0,:]*match
        nd[1:,1,1:]+=diff[:,1,:]*match+diff[:,0,:]*(~match)
        d=nd
        tot=a.sum(1);na=np.zeros_like(a);na[:,0]=tot*row[0];na[:,1:]=a[:,1:]*row[1:];na[1:,1:]+=np.maximum(tot[:-1,None]-a[:-1,1:],0.)*row[1:];a=na
    exact=float(d[L,0].sum());sub=float(d[L,1].sum());any_len=float(a[L].sum())
    if exact+sub>any_len+1e-10 or any_len>1+1e-10:raise ValueError('mass violation')
    return exact,sub,any_len
def mass_features(logp,query,occurrence):
    if not np.isfinite(occurrence) or not 0<=occurrence<=1+1e-10:raise ValueError('event mass')
    e,s,n=substitution_mass(logp,query);safe=lambda p:np.log(max(float(p),1e-100));L=len(query)
    # length and duration features are explicit; conditioning cannot fabricate event mass.
    return np.array([safe(occurrence),safe(occurrence)/L,safe(e),safe(e)/L,safe(e)-safe(e+s),safe(e)-safe(n),safe(e+s)-safe(n),float(L),np.log(max(len(logp),1)/L)],float)
