"""Offline attribution of misses under fixed candidate mask and actual service trace.

No reference interval or label is allowed to steer candidate generation. This
diagnostic separates selection, verifier, and deadline failures after replay.
"""
from math import isfinite

def event_ceiling(positive_flows,rows,decision_delay_ms,sample_rate=16000,tail_samples=8000):
    if len(rows)!=len(decision_delay_ms) or sample_rate<=0 or tail_samples<0:
        raise ValueError('invalid trace')
    positives=set(positive_flows)
    legal=set();verified=set();ontime=set()
    for r,delay in zip(rows,decision_delay_ms):
        if not isfinite(delay)or delay<0 or r['cut']<r['lo'] or r['end']<r['start']:
            raise ValueError('invalid trace interval or delay')
        f=r['flow']
        if f not in positives or not r['query_legal'] or r['cut']<=r['start'] or r['lo']>=r['end'] or r['cut']>r['end']+tail_samples:continue
        legal.add(f)
        if r['verified']:
            verified.add(f)
            if r['cut']+delay*sample_rate/1000<=r['end']+tail_samples:ontime.add(f)
    return dict(total=len(positives),legal=len(legal),teacher_pass=len(verified),teacher_service_ontime=len(ontime),miss_gate=len(positives-legal),miss_teacher=len(legal-verified),miss_service=len(verified-ontime))
