"""Matched-support delayed weak CTC occupancy distillation (training only)."""
import numpy as np

def delayed_occupancy(logp, occupancy, delays, radius=2, uniform_time=False):
    """Minimum KL across shifts; identical teacher interior for every delay.
    Positive delay compares later student emissions with earlier teacher
    targets. No padding or wrapping; discarded edge mass is reported.
    Gradients act on student logits, and ties choose the first shift.
    This is not a true phone boundary oracle or an inference buffer.
    """
    p=np.asarray(logp,dtype=np.float64);q=np.asarray(occupancy,dtype=np.float64)
    if (p.ndim!=2 or p.shape!=q.shape or not np.isfinite(p).all() or
        not np.isfinite(q).all() or np.any(q<0) or not np.allclose(q.sum(1),1,atol=1e-8) or
        not np.allclose(np.exp(p).sum(1),1,atol=1e-8)):
        raise ValueError('invalid normalized matrices')
    if type(radius) is not int or radius<0 or not delays or len(p)<=2*radius:
        raise ValueError('empty support')
    if any(type(d) is not int or abs(d)>radius for d in delays):
        raise ValueError('invalid shifts')
    idx=np.arange(radius,len(p)-radius)
    target=q[idx].copy()
    if uniform_time:target[:]=target.mean(0)
    entropy=float(np.sum(target*np.log(np.maximum(target,1e-300)))/len(idx))
    losses=[entropy-float(np.sum(target*p[idx+d])/len(idx)) for d in delays]
    best=int(np.argmin(losses));d=delays[best]
    g=np.zeros_like(p);g[idx+d]=(np.exp(p[idx+d])-target)/len(idx)
    full=float((1-q[:,0]).sum());kept=float((1-q[idx,0]).sum())
    return losses[best],g,d,dict(frames=len(idx),nonblank_mass=full,retained_nonblank_mass=kept)

def resample_occupancy(occupancy, length):
    """Normalized-time linear transport, preserving class probability mass.
    This is a weak matched-text donor control, not verified phone alignment.
    """
    p=np.asarray(occupancy,dtype=np.float64)
    if (p.ndim!=2 or len(p)<2 or p.shape[1]<2 or type(length) is not int or length<2
        or not np.isfinite(p).all() or np.any(p<0) or not np.allclose(p.sum(1),1,atol=1e-8)):
        raise ValueError('invalid occupancy or length')
    pos=np.linspace(0,len(p)-1,length);lo=np.floor(pos).astype(int);hi=np.minimum(lo+1,len(p)-1);w=pos-lo
    return (1-w[:,None])*p[lo]+w[:,None]*p[hi]
