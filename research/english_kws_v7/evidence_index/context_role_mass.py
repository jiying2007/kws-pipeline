"""Distinguish disjoint CTC sequence union from mean under variant prior.
Keep role-specific unreachable and cross-role alias separate.
No acceptance gate or phonetic truth is implied.
"""
import numpy as np
from context_ctc import masked_ctc

def variant_masses(x,clock,bracket,prefix,roles,suffix,slack=0):
    x=np.asarray(x,float);c=np.asarray(clock,int)
    if c.shape!=(len(x),)or not len(c)or np.any(c[1:]<=c[:-1]):raise ValueError("bad clock")
    if bracket is None:lo,hi,pe,ss=0,len(c),len(c),0
    else:
        a,b=bracket
        if not 0<=a<b or slack<0:raise ValueError("bad bracket")
        lo=int(np.searchsorted(c,a-slack));hi=int(np.searchsorted(c,b+slack,side='right'));pe=int(np.searchsorted(c,a+slack,side='right'));ss=int(np.searchsorted(c,b-slack))
    pre=tuple(v for p in prefix for v in p);post=[()]
    for k in range(1,len(suffix)+1):post.append(tuple(v for p in suffix[:k]for v in p))
    seen=set();R=[]
    for role in roles:
        d={}
        for w in map(tuple,role):
            for tail in post:
                q=pre+w+tail;s=[(0,pe)]*len(pre)+[(lo,hi)]*len(w)+[(ss,len(c))]*len(tail)
                if q in d and d[q]!=s:return dict(status="INTRAROLE_SUPPORT_ALIAS",roles=[])
                d[q]=s
        if not d:return dict(status="EMPTY_ROLE",roles=[])
        if seen.intersection(d):return dict(status="CROSSROLE_ALIAS",roles=[])
        seen.update(d)
        m=np.array([masked_ctc(x,p,s)for p,s in d.items()])
        finite=np.isfinite(m);u=float(np.logaddexp.reduce(m))if finite.any()else None
        R.append(dict(strings=len(m),reachable=int(finite.sum()),union=u,mean=u-np.log(len(m))if u is not None else None))
    return dict(status="COMPARABLE"if all(r['reachable'] for r in R)else"UNREACHABLE_ROLE",roles=R)
