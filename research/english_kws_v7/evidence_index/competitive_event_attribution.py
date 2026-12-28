"""Diagnostic attribution of frozen competing event misses.
Require one-to-one weak-window matching. No threshold selection/model promotion.
"""
import numpy as np
from one_to_one_events import match
from event_count_loss import rearm
from candidate_grid_fit import rising_events

def attribute(t, own, rival, boundary, centers, late):
    t=np.asarray(t,float);a=np.asarray(own,float);b=np.asarray(rival,float);g=np.asarray(boundary,float);c=np.asarray(centers,float)
    if t.ndim!=1 or any(x.shape!=t.shape for x in (a,b,g))or not np.isfinite(np.column_stack([t,a,b,g])).all()or np.any(np.diff(t)<=0):
        raise ValueError('invalid score trace')
    s=np.minimum(a,a-b);r=rising_events(s);ev=rearm(s,g)
    m=match(t[ev],c,0,late);matched={j for _,j in m['pairs']};out=[]
    for j,x in enumerate(c):
        w=(t>=x)&(t<=x+late)
        if j in matched:reason='matched'
        elif not w.any():reason='no_frame'
        elif not (a[w]>0).any():reason='below_blank'
        elif not (s[w]>0).any():reason='rival_wins'
        elif not ((t[r]>=x)&(t[r]<=x+late)).any():reason='positive_no_rise'
        elif not ((t[ev]>=x)&(t[ev]<=x+late)).any():reason='rearm_block'
        else:reason='matching_conflict'
        out.append(reason)
    return dict(reasons=out,events=ev,ungated=r,matching=m)
