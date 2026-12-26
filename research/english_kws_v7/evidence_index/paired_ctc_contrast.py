"""Source-balanced ordinary pronunciation contrast under common CTC support.
No forbidden wake-label reconstruction. Reference variants must be disjoint.
"""
import numpy as np
from temporal_relation import marginal_ctc

def paired_path_loss(logp,correct,rival,margin=.5):
    a={tuple(q)for q in correct};b={tuple(q)for q in rival}
    if not a or not b or a&b or len(a)!=len(correct)or len(b)!=len(rival)or not np.isfinite(margin)or margin<0:raise ValueError('invalid paired pronunciation paths')
    n=max(max(map(len,a)),max(map(len,b)))
    l,g=marginal_ctc(logp,correct,reference_length=n);r,h=marginal_ctc(logp,rival,reference_length=n)
    z=margin+l-r
    d=float(np.exp(-np.logaddexp(0,-z)))
    return float(np.logaddexp(0,z)),d*(g-h),dict(correct_loss=l,rival_loss=r,common_length=n)

def balanced_pair_schedule(groups,steps,per_source,seed):
    """Equal presentations per source; group sampling cycles before reuse."""
    if type(steps)is not int or steps<1 or type(per_source)is not int or per_source<1 or not groups:raise ValueError('bad schedule')
    rng=np.random.default_rng(seed)
    by={}
    for q in groups:
        src,i=q['source'],q['id'];by.setdefault(src,[]).append(i)
    if any(len(set(v))!=len(v)for v in by.values()):raise ValueError('duplicate pair identity')
    order={k:list(rng.permutation(v))for k,v in by.items()};out=[]
    for _ in range(steps):
        row=[]
        for k in sorted(by):
            for j in range(per_source):
                if not order[k]:order[k]=list(rng.permutation(by[k]))
                row.append(int(order[k].pop()))
        out.append(row)
    return out
