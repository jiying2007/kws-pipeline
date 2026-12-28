"""One-sided task-gradient projection; not a guarantee for adaptive updates."""
import numpy as np

def protect_mixed_gradient(mixed,negative):
    if len(mixed)!=len(negative)or not len(mixed):raise ValueError('gradient inventory')
    a=[np.asarray(x,dtype=float)for x in mixed];b=[np.asarray(x,dtype=float)for x in negative]
    if any(x.shape!=y.shape or not(np.isfinite(x).all()and np.isfinite(y).all())for x,y in zip(a,b)):
        raise ValueError('gradient shape or nonfinite')
    dot=float(sum(np.vdot(x,y)for x,y in zip(a,b)));norm=float(sum(np.vdot(x,x)for x in a))
    coef=dot/norm if dot<0 and norm>0 else 0.
    out=[y-coef*x for x,y in zip(a,b)]
    post=float(sum(np.vdot(x,y)for x,y in zip(a,out)))
    return out,dict(dot_before=dot,dot_after=post,projected=coef<0,coefficient=coef)
