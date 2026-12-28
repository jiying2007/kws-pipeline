"""Discrete group-level source assignment with exact quotas and deterministic ties."""
import numpy as np

def assign_sources(scores,quotas,maximize=True):
    """Choose one source per lexical group, exactly preserving source counts.
    Each column is a source. No held validation information should be passed.
    Lexicographically smallest assignment breaks exact numeric ties.
    """
    a=np.asarray(scores,dtype=np.float64)
    if a.ndim!=2 or min(a.shape)<1 or not np.isfinite(a).all():
        raise ValueError('invalid scores')
    if len(quotas)!=a.shape[1] or any(type(x) is not int or x<0 for x in quotas) or sum(quotas)!=len(a):
        raise ValueError('invalid exact source quotas')
    Q=tuple(quotas);states={tuple(0 for _ in Q):(0.,())}
    sign=1 if maximize else -1
    for row in a:
        nxt={}
        for counts,(total,order)in states.items():
            for j,q in enumerate(Q):
                if counts[j]>=q:continue
                c=list(counts);c[j]+=1;c=tuple(c);v=(total+sign*float(row[j]),order+(j,))
                old=nxt.get(c)
                if old is None or v[0]>old[0] or (v[0]==old[0]and v[1]<old[1]):nxt[c]=v
        states=nxt
    if Q not in states:raise ValueError('infeasible quotas')
    v,assignment=states[Q];return assignment,sign*v
