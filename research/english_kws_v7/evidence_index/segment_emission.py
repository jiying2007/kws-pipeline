"""Open segment decoding from finite per-segment class logits.

Input [end_index, duration_minus_one, class] contains potentials for all
segments. Invalid (duration > end+1) cells are ignored. Class 0 is blank,
other labels emit exactly one token. The partition sums all legal paths.
"""
import numpy as np

def decode(scores):
    x=np.asarray(scores,dtype=np.float64)
    if x.ndim!=3 or min(x.shape)<1 or x.shape[-1]<2 or not np.isfinite(x).all():
        raise ValueError('invalid segment potential grid')
    T,D,C=x.shape;best=np.full(T+1,-np.inf);z=best.copy();best[0]=z[0]=0.;back=[]
    for t in range(1,T+1):
        k=min(t,D);d=np.arange(1,k+1);a=x[t-1,:k]
        val=best[t-d,None]+a;j,c=np.unravel_index(val.argmax(),val.shape)
        best[t]=val[j,c];back.append((int(j+1),int(c)))
        z[t]=np.logaddexp.reduce((z[t-d,None]+a).ravel())
    t=T;path=[]
    while t:
        d,c=back[t-1];path.append((t-d,t,c));t-=d
    path.reverse()
    return [c for _,_,c in path if c],float(best[T]-z[T]),path,float(z[T])
