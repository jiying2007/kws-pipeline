"""Bounded causal segment decision. The delay is real decision latency.
Every possible edge ending at a tick is considered, but consumed audio
is never reused. Pending state is not flushed without future samples.
"""
import numpy as np
from ordered_segment_graph import _validate
def bounded_emit(scores,delay_ticks):
    z=_validate(scores)
    if not isinstance(delay_ticks,(int,np.integer)) or delay_ticks<0:raise ValueError('invalid delay')
    last=-1;pending=None;out=[]
    for t in range(len(z)):
        n=min(z.shape[1],t-last)
        if n<=0:continue
        j=int(np.argmax(z[t,:n]));age,role=divmod(j,z.shape[2]);v=float(z[t,age,role])
        if v>0:
            if pending is None:pending=(t+delay_ticks,(t-age,t,role,v))
            elif v>pending[1][3]:pending=(pending[0],(t-age,t,role,v))
        if pending and t==pending[0]:
            out.append((*pending[1],t));last=t;pending=None
    return out
