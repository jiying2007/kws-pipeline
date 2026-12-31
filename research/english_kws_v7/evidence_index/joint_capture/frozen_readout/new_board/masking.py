"""Shared-clock body removal and equal-length carrier sham.
Only clean source speech is attenuated; same frozen background residual added to every arm.
"""
import numpy as np
def plan_pair(spans,n,pad=3200,guard=640):
    lo=max(pad,min(a for a,b in spans)-guard);hi=min(n-pad,max(b for a,b in spans)+guard)
    if hi<=lo or not all(lo<=a<b<=hi for a,b in spans):raise ValueError('body coverage')
    width=hi-lo
    # Predeclared prefix sham: closest preceding equal-duration interval with 160-sample gap.
    end=lo-160;start=end-width
    if start<pad+160:return dict(body=[lo,hi],sham=None,reason='INSUFFICIENT_COMMON_PREFIX')
    return dict(body=[lo,hi],sham=[start,end],reason='OK')
def attenuate(x,span,taper=160):
    a,b=span
    if not (0<=a<b<=len(x) and b-a>=2*taper):raise ValueError('span')
    alpha=np.ones(b-a);edge=.5-.5*np.cos(np.linspace(0,np.pi,taper));alpha[:taper]=edge;alpha[-taper:]=edge[::-1]
    z=np.asarray(x,dtype=np.float64).copy();z[a:b]*=(1-alpha)
    return z
