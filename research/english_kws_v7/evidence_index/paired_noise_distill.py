"""Pairwise clean/noisy acoustic distillation contract.
A clean teacher can guide a noisy observation only on the same physical frame grid.
No target audio or new labels are introduced by this selection.
"""
import numpy as np
def select_teacher(clean,noisy,student_is_noisy,use_clean_teacher):
    a,b=np.asarray(clean),np.asarray(noisy)
    if a.shape!=b.shape or a.ndim!=2 or not len(a) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('paired teacher geometry/data mismatch')
    return a if use_clean_teacher or not student_is_noisy else b
def minimum_ctc_frames(path):
    p=tuple(path)
    if not p or any(type(x) is not int or x<=0 for x in p):raise ValueError('nonblank path required')
    return len(p)+sum(a==b for a,b in zip(p,p[1:]))
def conservative_cut(candidate,baseline):
    # No finite calibration means no new admission, and never lower a finite baseline.
    if baseline is None:return None
    if not np.isfinite(baseline):raise ValueError('invalid baseline threshold')
    if candidate is None:return baseline
    if not np.isfinite(candidate):raise ValueError('invalid candidate threshold')
    return max(candidate,baseline)
