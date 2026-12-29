"""Fold a constrained linear low-rank residual into an existing output matrix.
No changes to base parameters or bias, no runtime extra layer after folding.
"""
import numpy as np
def fold_output(base,down,up):
    a,b,c=map(np.asarray,(base,down,up))
    if any(x.ndim!=2 or x.dtype!=np.float32 or not np.isfinite(x).all() for x in (a,b,c)):
        raise ValueError('finite float32 matrices required')
    if not 0<b.shape[0]<=min(a.shape) or b.shape[1]!=a.shape[1] or c.shape!=(a.shape[0],b.shape[0]):
        raise ValueError('rank or shape mismatch')
    return a+c@b
