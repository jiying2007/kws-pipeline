"""Scoped research endpoint envelopes and nested occurrence penalties.
These functions don't turn model-conditioned timestamps into physical truth.
"""
import math

def endpoint_envelope(frame_a, frame_b, offsets_a, offsets_b, origin,
                      step=320):
    """Inclusive coordinate envelope on two independently declared grids."""
    if any(type(x) is not int for x in (frame_a,frame_b,origin,step,*offsets_a,*offsets_b)) or min(frame_a,frame_b)<0 or step<=0:
        raise ValueError('invalid coordinate')
    if len(offsets_a)!=2 or len(offsets_b)!=2 or offsets_a[0]>offsets_a[1] or offsets_b[0]>offsets_b[1]:
        raise ValueError('invalid offsets')
    a=origin+frame_a*step;b=origin+frame_b*step
    return min(a+offsets_a[0],b+offsets_b[0]),max(a+offsets_a[1],b+offsets_b[1])

def match_envelope(events, lo, hi, early=1600, late=12000):
    """Robust match across the entire declared end interval; possible separately."""
    if any(type(x)is not int for x in (lo,hi,early,late,*events)) or lo>hi or min(early,late)<0:
        raise ValueError('invalid event envelope')
    robust=any(hi-early<=x<=lo+late for x in events)
    possible=any(lo-early<=x<=hi+late for x in events)
    return robust,possible

def nested_penalty(full,body,exponent):
    """Keep absolute full score, penalize conditional support versus body.
    Same visible window and completion horizon are caller prerequisites.
    """
    if not math.isfinite(full) or not math.isfinite(body) or not 0<=full<=1 or not 0<=body<=1 or full-body>1e-7 or exponent not in (0,.5,1):
        raise ValueError('invalid nested occurrence')
    if exponent==0:return full
    return full*min(1,full/body)**exponent if body else 0.
