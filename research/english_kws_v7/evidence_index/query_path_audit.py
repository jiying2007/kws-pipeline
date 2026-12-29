"""Independent observer path audit, not a pronunciation ground truth.
Frame indices refer only to the observer's own output clock.
"""
import numpy as np
def collapse_spans(logp):
    p=np.asarray(logp)
    if p.ndim!=2 or not len(p) or p.shape[1]<2 or not np.isfinite(p).all():raise ValueError('invalid posterior')
    a=np.argmax(p,axis=1);out=[]
    for i,v in enumerate(a):
        if v==0:continue
        if i==0 or v!=a[i-1]:out.append([int(v),i,i])
        else:out[-1][2]=i
    return out
def min_substring_edit(query,decoded):
    """Minimum Levenshtein cost against any contiguous substring (empty allowed)."""
    q=tuple(query);d=tuple(decoded)
    if not q or any(x<=0 for x in q)or any(x<=0 for x in d):raise ValueError('nonblank query/decoded IDs required')
    prev=np.zeros(len(d)+1,dtype=np.int64)
    for i,v in enumerate(q,1):
        cur=np.empty(len(d)+1,dtype=np.int64);cur[0]=i
        for j,w in enumerate(d,1):cur[j]=min(prev[j]+1,cur[j-1]+1,prev[j-1]+(v!=w))
        prev=cur
    return int(prev.min())
def assess(logp,query,recent_frames=24):
    q=tuple(int(x)for x in query)
    if not q or any(x<=0 for x in q)or type(recent_frames)is not int or recent_frames<1:raise ValueError('invalid query')
    s=collapse_spans(logp);d=tuple(x[0]for x in s)
    hits=[i for i in range(len(d)-len(q)+1)if d[i:i+len(q)]==q]
    if hits:
        i=hits[-1];first=s[i][1];end=s[i+len(q)-1][1];last=s[i+len(q)-1][2]
    else:first=end=last=None
    return dict(exact=bool(hits),recent_exact=bool(hits and end>=max(0,len(logp)-recent_frames)),edit=min_substring_edit(q,d),query_tokens=len(q),first_frame=first,last_token_start_frame=end,last_token_end_frame=last,frames=len(logp))
def prefix_body_decomposition(logp,prefix,body,boundary_ids=()):
    """Exact parts and adjacency; boundary-only rescue is diagnostic, not scoring.
    Do not allow deletion of arbitrary acoustic phone tokens.
    """
    p=tuple(int(x)for x in prefix);b=tuple(int(x)for x in body);boundary=set(int(x)for x in boundary_ids)
    if not p or not b or any(x<=0 for x in p+b)or 0 in boundary or boundary.intersection(p+b):raise ValueError('invalid decomposition')
    obs=tuple(x[0]for x in collapse_spans(logp))
    pi=[i for i in range(len(obs)-len(p)+1)if obs[i:i+len(p)]==p];bi=[i for i in range(len(obs)-len(b)+1)if obs[i:i+len(b)]==b]
    gaps=[obs[i+len(p):j]for i in pi for j in bi if j>=i+len(p)]
    return dict(prefix_exact=bool(pi),body_exact=bool(bi),full_adjacent=any(len(x)==0 for x in gaps),ordered=bool(gaps),boundary_only=any(x and set(x)<=boundary for x in gaps),min_gap=min(map(len,gaps))if gaps else None)
def bounded_prefix_variants(prefixes,body,max_variants=4):
    """Observer-specific alternatives for an explicitly declared prefix only.
    This function does not discover alternatives or modify body identity.
    """
    b=tuple(int(x)for x in body)
    if not b or any(x<=0 for x in b)or type(max_variants)is not int or max_variants<1:raise ValueError('invalid body or cap')
    p=[]
    for seq in prefixes:
        q=tuple(int(x)for x in seq)
        if not q or any(x<=0 for x in q):raise ValueError('invalid prefix')
        if q not in p:p.append(q)
    if not p or len(p)>max_variants:raise ValueError('invalid variant count')
    return [z+b for z in p]
