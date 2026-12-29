"""Declared sample-availability contract for equal-index HuBERT/student snapshots.
The caller must perform and verify actual prefix-only inference and feature parity."""
import numpy as np
def selected_ticks(total_ticks, native_end, *, stride=4, leading=3200, extra=2560, teacher_first=400, student_first=560, hop=320):
    v=(total_ticks,native_end,stride,leading,extra,teacher_first,student_first,hop)
    if any(type(x)is not int for x in v)or min(total_ticks,stride,teacher_first,student_first,hop)<=0 or min(leading,extra)<0 or native_end<leading or not 0<=student_first-teacher_first<hop:raise ValueError('invalid clock')
    return [(t,student_first+t*hop)for t in range(0,total_ticks,stride)if leading<=student_first+t*hop<=native_end+extra]
def merge_other(logp):
    """Retain blank and 39 ARPA classes; sum extra classes, never discard mass."""
    x=np.asarray(logp,dtype=np.float64)
    if x.ndim!=2 or x.shape[1]!=43 or not len(x) or not np.isfinite(x).all() or np.max(np.abs(np.logaddexp.reduce(x,axis=1)))>1e-4:raise ValueError('invalid 43-class posterior')
    return np.concatenate([x[:,:40],np.logaddexp.reduce(x[:,40:],axis=1,keepdims=True)],1)
