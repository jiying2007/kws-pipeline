"""Verify paired-source training without changing the semantic supervision or budget."""
import numpy as np

def paired_schedule(count,steps,seed):
    if type(count)is not int or type(steps)is not int or count<=0 or steps<=0:raise ValueError("invalid schedule extent")
    rng=np.random.default_rng(seed)
    return np.stack([rng.integers(0,count,steps),rng.integers(0,count,steps)],axis=1)

def validate_pairs(pairs,forbidden_ids):
    seen=set()
    if not pairs:raise ValueError("empty pairs")
    for a,b in pairs:
        if a['path']!=b['path'] or a['partition']!='dev' or b['partition']!='dev':raise ValueError("semantic or partition mismatch")
        for row in (a,b):
            if row['i'] in forbidden_ids:raise ValueError("held or diagnostic member")
        k=(a['i'],b['i'])
        if k in seen:raise ValueError("duplicate pair")
        seen.add(k)
    return len(seen)

def source_budget(schedule,arm):
    s=np.asarray(schedule)
    if s.ndim!=2 or s.shape[1]!=2 or len(s)==0 or not np.issubdtype(s.dtype,np.integer)or np.any(s<0):raise ValueError("invalid schedule")
    if arm=='old':return (s.size,0)
    if arm=='little':return (0,s.size)
    if arm=='mixed':return (len(s),len(s))
    raise ValueError("unknown arm")
