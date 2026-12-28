"""Sequence alternatives are not physical occurrence labels.
A deleted token span can map several physical occurrences to the same sequence.
A topology-only null score is a diagnostic, not acceptance evidence.
"""
from collections import defaultdict
import numpy as np
from deletion_odds import batch_mass

def deletion_classes(tokens, spans):
    q=tuple(tokens); groups=defaultdict(list); last=0
    for i,(a,b) in enumerate(spans):
        if a!=last or not a<b<=len(q):
            raise ValueError("occurrence spans must partition token sequence")
        groups[q[:a]+q[b:]].append(i);last=b
    if last!=len(q):raise ValueError("incomplete occurrence partition")
    return {k:tuple(v) for k,v in groups.items()}

def excess_mass(x, paths):
    """log mean path likelihood (uniform alignment prior removed).
    Unreachable alternatives return -inf, never fabricate an acoustic result.
    """
    x=np.asarray(x,float)
    vals=[]
    for p in paths:
        m=batch_mass(x,p)
        n=batch_mass(np.zeros_like(x),p)
        y=np.full_like(m,-np.inf)
        ok=np.isfinite(n)
        y[ok]=m[ok]-n[ok]
        vals.append(y)
    if not vals:raise ValueError("empty alternatives")
    return np.stack(vals,axis=-1)

def competing_roles(x, roles):
    """Compute raw and topology-neutral scores for disjoint variant sets.
    Alias across roles is unidentifiable (e.g. dialectal homophones).
    No scores are returned for a case if a whole role is unreachable.
    """
    x=np.asarray(x,float)
    seen=set();raw=[];neutral=[]
    for role in roles:
        variants=sorted(set(map(tuple,role)))
        if not variants or any(v in seen for v in variants):
            return None
        seen.update(variants)
        m=np.stack([batch_mass(x,p) for p in variants],axis=-1)
        a=excess_mass(x,variants)
        if not np.isfinite(m).any(axis=1).all():return None
        raw.append(np.logaddexp.reduce(m,axis=1)-np.log(len(variants)))
        neutral.append(np.logaddexp.reduce(a,axis=1)-np.log(len(variants)))
    if len(raw)<2:raise ValueError("at least two distinct roles")
    return np.stack(raw,axis=1),np.stack(neutral,axis=1)
