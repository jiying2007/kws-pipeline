"""Verify legacy typed scalar receipts, then compare actual float32 inputs."""
import hashlib
import math
import numpy as np

def same_render_scales(voice,seed,old,new,old_sha,new_sha):
    if type(voice) is not int or type(seed) is not int:return False
    if any(type(v) not in (int,float) or not math.isfinite(v) for v in [*old,*new]):return False
    if len(old)!=3 or len(new)!=3:return False
    def digest(v):return hashlib.sha256(str([voice,list(v),seed]).encode()).hexdigest()
    if digest(old)!=old_sha or digest(new)!=new_sha:return False
    with np.errstate(over='ignore'):
        a,b=np.asarray(old,dtype='<f4'),np.asarray(new,dtype='<f4')
    return bool(np.isfinite(a).all() and np.isfinite(b).all() and np.array_equal(a.view('<u4'),b.view('<u4')))
