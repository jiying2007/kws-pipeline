"""Non-oracular query competition on a fixed panel, with absolute mass."""
import numpy as np
def competitive_scores(masses,mode):
    p=np.asarray(masses,dtype=float)
    if p.ndim!=1 or len(p)<2 or not np.isfinite(p).all()or np.any(p<0)or np.any(p>1):raise ValueError("invalid query masses")
    if mode=='absolute':return p.copy()
    # Exact strongest competing query; ties are not a unique winner.
    order=np.argsort(p,kind='stable');top=order[-1];other=np.full(len(p),p[top]);other[top]=p[order[-2]]
    if mode=='winner':return np.where(p>other,p,0.)
    if mode=='joint':return p*p/np.maximum(p+other,1e-300)
    raise ValueError("invalid mode")
